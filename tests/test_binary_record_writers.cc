#include <gtest/gtest.h>

#include "hosq/format/cbor/writer.hh"
#include "hosq/format/msgpack/writer.hh"
#include "hosq/hosq.hh"
#include "hosq/types.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;

template <template <std::size_t, std::size_t> class Writer>
void check_record_writer() {
  constexpr auto unlimited = std::numeric_limits<std::size_t>::max();

  struct Row {
    hosq::Field<"s", cursor_test::Text, types::alias<"old">> text;
    hosq::Field<"flag", types::Bool> flag;
    hosq::Field<"v", cursor_test::List<types::Float64>> samples;
    hosq::Optional<"n", cursor_test::List<types::Int64>> numbers;
  };

  using Pipe = std::remove_cv_t<decltype(encode::value)>;
  static_assert(detail::record_encode::is_record<Writer<64, unlimited>, Row, true>());
  const auto run = []<class W>(auto& rows, std::string& out, bool native) -> auto {
    W w(out);
    if (native)
      ext::EncodePipeline<W, Pipe>::encode(rows, w);
    else
      (void)detail::encode_native_value(rows, w);
    if (!w.error()) (void)w.write({0, TokenType::End, 0});
    return w.error();
  };
  for (std::size_t n :
       {0u, 1u, 15u, 16u, 31u, 32u, 255u, 256u, 4070u, 4095u, 4096u, 4097u, 65536u}) {
    std::vector<Row> rows(4);
    *rows[1].text = std::string(n, 'x');
    *rows[1].flag = false;
    (*rows[2].numbers).emplace();
    *rows[2].samples = std::vector<double>{-0.0, std::numeric_limits<double>::infinity()};
    *rows[3].numbers = std::vector<std::int64_t>{-129, -33, 128, INT64_MIN, INT64_MAX};
    *rows[3].text = "end";
    auto check = [&]<class W>() -> auto {
      std::string fast, ref;
      auto f = run.template operator()<W>(rows, fast, true);
      auto r = run.template operator()<W>(rows, ref, false);
      EXPECT_EQ(fast, ref);
      EXPECT_EQ(f.code, r.code);
      EXPECT_EQ(f.offset, r.offset);
      EXPECT_EQ(f.detail, r.detail);
      EXPECT_EQ(f.path, r.path);
    };
    check.template operator()<Writer<64, unlimited>>();
    check.template operator()<Writer<2, unlimited>>();
    check.template operator()<Writer<64, 20>>();
    *rows[3].text = std::string("bad") + static_cast<char>(0xff);
    check.template operator()<Writer<64, unlimited>>();
  }
  std::vector<Row> rows(2);
  *rows[0].text = "alias";
  *rows[1].text = "other";
  auto original = rows;
  std::string snapshot = *rows[0].text;
  auto ref = run.template operator()<Writer<64, unlimited>>(original, snapshot, false);
  auto result = run.template operator()<Writer<64, unlimited>>(rows, *rows[0].text, true);
  EXPECT_EQ(result.code, ref.code);
  EXPECT_EQ(*rows[0].text, snapshot);
}

TEST(BinaryRecordWriter, SmallTextValidatesEveryByteBeforePublishingTheRow) {
  struct Row {
    hosq::Field<"s", cursor_test::Text> text;
  };
  const auto check = []<class W>(const std::string& input) -> auto {
    std::vector<Row> rows(1);
    *rows[0].text = input;
    std::string batch, normal;
    W a(batch), b(normal);
    ext::EncodePipeline<W, std::remove_cv_t<decltype(encode::value)>>::encode(rows, a);
    (void)detail::encode_native_value(rows, b);
    if (!a.error()) (void)a.write({0, TokenType::End, 0});
    if (!b.error()) (void)b.write({0, TokenType::End, 0});
    EXPECT_EQ(batch, normal);
    EXPECT_EQ(a.error().code, b.error().code);
    EXPECT_EQ(a.error().offset, b.error().offset);
    EXPECT_EQ(a.error().path, b.error().path);
  };
  for (std::size_t n = 0; n <= 33; ++n) {
    std::string input(n, 'a');
    for (std::size_t i = 0; i <= n; ++i) {
      for (auto insertion : {std::string{}, std::string("\xcc\x81"), std::string("\xf0\x90\x80\x80"),
                             std::string("\xff"), std::string("\xe2\x80")}) {
        auto text = input;
        text.insert(i, insertion);
        check.template operator()<msgpack::Writer<>>(text);
        check.template operator()<cbor::Writer<>>(text);
      }
    }
  }
}

TEST(BinaryRecordWriter, MessagePackStagingAndDiagnostics) {
  check_record_writer<msgpack::Writer>();
}

TEST(BinaryRecordWriter, CborStagingAndDiagnostics) { check_record_writer<cbor::Writer>(); }

TEST(BinaryRecordWriter, DefiniteArrayHeaderBoundariesMatchScalarEncoding) {
  struct Row {
    hosq::Field<"v", types::Bool> flag;
  };

  using Pipe = std::remove_cv_t<decltype(encode::value)>;
  auto check = []<class Writer>(const std::vector<Row>& rows) -> void {
    std::string fast, reference;
    Writer batch(fast), scalar(reference);
    ext::EncodePipeline<Writer, Pipe>::encode(rows, batch);
    ASSERT_TRUE(detail::encode_native_value(rows, scalar));
    (void)batch.write({0, TokenType::End, 0});
    (void)scalar.write({0, TokenType::End, 0});
    ASSERT_FALSE(batch.error());
    ASSERT_FALSE(scalar.error());
    EXPECT_EQ(fast, reference);
  };
  for (const auto n : {15u, 16u, 23u, 24u, 255u, 256u, 65535u, 65536u}) {
    SCOPED_TRACE(n);
    std::vector<Row> rows(n);
    *rows.back().flag = true;
    check.template operator()<cbor::Writer<>>(rows);
    check.template operator()<msgpack::Writer<>>(rows);
  }
}

TEST(BinaryRecordWriter, KnownArrayHeaderReplaysFailuresAtTheOriginalOffset) {
  struct Row {
    hosq::Field<"text", cursor_test::Text> text;
  };

  using Pipe = std::remove_cv_t<decltype(encode::value)>;
  const auto check = []<class Writer>() -> auto {
    const auto encode = [](auto& rows, std::size_t prefix, bool specialized) -> auto {
      std::string out = "existing output";
      Writer writer(out);
      if (prefix) {
        (void)writer.write({0, TokenType::ArrayBegin, 0});
        (void)writer.write_string(std::string(prefix, 'p'));
      }
      if (specialized)
        ext::EncodePipeline<Writer, Pipe>::encode(rows, writer);
      else
        (void)detail::encode_native_value(rows, writer);
      if (!writer.error() && prefix) (void)writer.write({0, TokenType::ArrayEnd, 0});
      if (!writer.error()) (void)writer.write({0, TokenType::End, 0});
      return std::pair(out, writer.error());
    };
    for (const auto count : {16u, 24u, 256u}) {
      std::vector<Row> rows(count);
      for (auto& row : rows) *row.text = std::string(4096, 'x');
      for (const auto prefix : {0u, 17u, 4092u, 4096u}) {
        for (const auto index : {0u, count / 2, count - 1, count}) {
          if (index < count) (*rows[index].text).back() = static_cast<char>(0xff);
          const auto [fast, failure] = encode(rows, prefix, true);
          const auto [reference, expected] = encode(rows, prefix, false);
          EXPECT_EQ(fast, reference);
          EXPECT_EQ(failure.code, expected.code);
          EXPECT_EQ(failure.offset, expected.offset);
          EXPECT_EQ(failure.detail, expected.detail);
          EXPECT_EQ(failure.path, expected.path);
          if (index < count) (*rows[index].text).back() = 'x';
        }
      }
    }
  };
  check.template operator()<cbor::Writer<>>();
  check.template operator()<msgpack::Writer<>>();
}

TEST(BinaryRecordWriter, LongTextWithTrailingFieldsMatchesScalarAndReplays) {
  struct Row {
    hosq::Field<"text", cursor_test::Text> text;
    hosq::Field<"numbers", cursor_test::List<types::Int64>> numbers;
  };

  using Pipe = std::remove_cv_t<decltype(encode::value)>;
  const auto check = []<class Writer>() -> auto {
    const auto write = [](const auto& rows, bool specialized) -> auto {
      std::string out = "existing output";
      Writer writer(out);
      (void)writer.write({0, TokenType::ArrayBegin, 0});
      (void)writer.write_string(std::string(4092, 'p'));
      if (specialized)
        ext::EncodePipeline<Writer, Pipe>::encode(rows, writer);
      else
        (void)detail::encode_native_value(rows, writer);
      if (!writer.error()) (void)writer.write({0, TokenType::ArrayEnd, 0});
      if (!writer.error()) (void)writer.write({0, TokenType::End, 0});
      return std::pair{out, writer.error()};
    };
    for (const auto n : {32u, 192u, 3071u, 3072u, 3968u, 4095u, 4096u, 8192u, 8193u}) {
      std::vector<Row> rows(n < 256 ? 256 : 32);
      for (auto& row : rows) {
        std::string text(n, 'x');
        text.replace(15, 4, "\xf0\x90\x80\x80");
        *row.text = std::move(text);
        *row.numbers = std::vector<std::int64_t>(n == 192 ? 1 : 26, INT64_MAX);
      }
      for (const auto bad : {rows.size(), std::size_t{0}, rows.size() / 2, rows.size() - 1}) {
        SCOPED_TRACE(n);
        SCOPED_TRACE(bad);
        if (bad < rows.size()) (*rows[bad].text)[16] = static_cast<char>(0xff);
        const auto [actual, err] = write(rows, true);
        const auto [expected, ref] = write(rows, false);
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(err.code, ref.code);
        EXPECT_EQ(err.offset, ref.offset);
        EXPECT_EQ(err.detail, ref.detail);
        EXPECT_EQ(err.path, ref.path);
        EXPECT_EQ(err.code, bad < rows.size() ? ErrorCode::invalid_utf8 : ErrorCode::ok);
        if (bad < rows.size()) (*rows[bad].text)[16] = static_cast<char>(0x90);
      }
    }
  };
  check.template operator()<cbor::Writer<>>();
  check.template operator()<msgpack::Writer<>>();
}

TEST(BinaryRecordWriter, ColdReplayDoesNotReenterTheEnclosingOperation) {
  struct Row {
    hosq::Field<"text", cursor_test::Text> text;
  };

  using Pipe = std::remove_cv_t<decltype(encode::value)>;
  std::vector<Row> rows(32);
  *rows[0].text = std::string(4096, 'a');
  *rows[1].text = std::string(4096, 'b') + static_cast<char>(0xff);
  const auto check = [&]<class Writer>() -> auto {
    std::string out;
    Writer writer(out);
    unsigned operations = 0;
    unsigned locations = 0;
    const auto location = [&]() -> auto {
      ++locations;
      return PathSegment::field("records");
    };
    EXPECT_FALSE(hosq::encode_at(writer, location, [&]() -> auto {
      ++operations;
      ext::EncodePipeline<Writer, Pipe>::encode(rows, writer);
      return !writer.error();
    }));
    EXPECT_FALSE(hosq::encode_at(writer, location, [&]() -> auto {
      ++operations;
      return true;
    }));
    EXPECT_EQ(operations, 1u);
    EXPECT_EQ(locations, 1u);
    const auto error = writer.error();
    EXPECT_EQ(error.code, ErrorCode::invalid_utf8);
    const ErrorPath expected{PathSegment::field("records"), PathSegment::element(1),
                             PathSegment::field("text")};
    EXPECT_EQ(error.path, expected);
  };
  check.template operator()<cbor::Writer<>>();
  check.template operator()<msgpack::Writer<>>();
}

}  // namespace
