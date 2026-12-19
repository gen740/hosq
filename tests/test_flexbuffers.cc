#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hosq/format/flexbuffers/reader.hh"
#include "hosq/format/flexbuffers/writer.hh"
#include "hosq/hosq.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;

// FlexBuffers maps store keys sorted lexicographically; ordered schemas
// match sorted key order while named fields accept any key order.
struct FlexPayload {
  hosq::Field<"big", types::Uint64> big;
  hosq::Field<"name", cursor_test::Text> name;
  hosq::Field<"neg", types::Int64> neg;
  hosq::Field<"none", types::Null> none;
  hosq::Field<"ok", types::Bool> ok;
  hosq::Field<"ratio", types::Float64> ratio;
  hosq::Field<"values", cursor_test::List<types::Int64>> values;
};

struct FlexRecord {
  hosq::Field<"id", types::Uint64> id;
  hosq::Entry<hosq::Key<"payload">,
              Elem<scan::object | decode::to<FlexPayload> | store::assign, encode::value>>
      payload;
};

TEST(FlexBuffersWriter, ReusedWorkspaceSurvivesLimitsAndDocumentMoves) {
  using Writer = flexbuffers::Writer<>;
  using Limited = flexbuffers::Writer<64, 128>;
  FlexRecord src;
  *src.id = 7;
  *src.payload->values = std::vector<std::int64_t>(512, 17);
  std::string wire;
  ASSERT_FALSE(dump<Writer>(src, wire));

  Document<> tree;
  tree.assign(std::string_view(wire));
  ASSERT_FALSE(parse<flexbuffers::Reader<>>(tree));
  std::string expected;
  ASSERT_FALSE(dump<Writer>(tree.view(), expected));
  std::string bounded;
  const auto reference = dump<Limited>(tree.view(), bounded);
  ASSERT_TRUE(reference);
  std::string out;
  ASSERT_FALSE(dump<Writer>(tree, out));
  EXPECT_EQ(out, expected);
  out.clear();
  const auto error = dump<Limited>(tree, out);
  EXPECT_EQ(error.code, reference.code);
  EXPECT_EQ(error.offset, reference.offset);
  EXPECT_EQ(out, bounded);

  Document<> moved;
  moved = std::move(tree);
  // A pending replacement must not invalidate the published tree or get
  // overwritten by the encoder's workspace.
  moved.assign(std::string_view(wire));
  out.clear();
  ASSERT_FALSE(dump<Writer>(moved, out));
  EXPECT_EQ(out, expected);
  ASSERT_FALSE(parse<flexbuffers::Reader<>>(moved));
  out.clear();
  ASSERT_FALSE(dump<Writer>(moved, out));
  EXPECT_EQ(out, expected);
}

TEST(FlexBuffersWriter, RoundTripsStructuredRecordsAndUnsortedKeys) {
  cursor_test::List<Elem<scan::object | decode::to<FlexRecord> | store::assign, encode::value>> src;
  for (std::size_t i = 0; i < 16; ++i) {
    FlexRecord r;
    *r.id = 500 + i;
    *r.payload->name = "flex_" + std::to_string(i);
    *r.payload->neg = -static_cast<std::int64_t>(i * 1000 + 7);
    *r.payload->big = std::uint64_t{1} << 60;
    *r.payload->ratio = static_cast<double>(i) * 0.125 + 0.5;
    *r.payload->ok = (i % 2) == 0;
    *r.payload->none = nullptr;
    *r.payload->values =
        std::vector<std::int64_t>{-100000, -1, 0, 42, std::numeric_limits<std::int64_t>::max()};
    src.value().push_back(std::move(r));
  }

  std::string out;
  ASSERT_FALSE(hosq::dump<flexbuffers::Writer<>>(src, out));

  cursor_test::List<Elem<scan::object | decode::to<FlexRecord> | store::assign, encode::value>> dst;
  const auto err = hosq::detail::parse_value<flexbuffers::Reader<>>(dst, out);
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(dst.value().size(), 16U);
  EXPECT_EQ(*dst.value()[0].id, 500U);
  EXPECT_EQ(*dst.value()[15].id, 515U);
  EXPECT_EQ(*dst.value()[15].payload->name, "flex_15");
  EXPECT_EQ(*dst.value()[15].payload->neg, -15007);
  EXPECT_EQ(*dst.value()[15].payload->big, std::uint64_t{1} << 60);
  EXPECT_DOUBLE_EQ(*dst.value()[15].payload->ratio, 2.375);
  EXPECT_FALSE(*dst.value()[15].payload->ok);
  EXPECT_EQ(
      *dst.value()[0].payload->values,
      (std::vector<std::int64_t>{-100000, -1, 0, 42, std::numeric_limits<std::int64_t>::max()}));
}

TEST(FlexBuffersReader, ProjectionSkipsUnknownNestedInConstantTime) {
  std::string raw;
  {
    flexbuffers::Writer<> w(raw);
    ASSERT_TRUE(w.write({0, TokenType::ObjectBegin, 0}).empty());
    ASSERT_TRUE(w.write_string("z_extra"));
    ASSERT_TRUE(w.write({0, TokenType::ArrayBegin, 0}).empty());
    ASSERT_TRUE(w.write_number(1));
    ASSERT_TRUE(w.write_string("deep"));
    ASSERT_TRUE(w.write({0, TokenType::ArrayEnd, 0}).empty());
    ASSERT_TRUE(w.write_string("a_id"));
    ASSERT_TRUE(w.write_number(999));
    ASSERT_TRUE(w.write({0, TokenType::ObjectEnd, 0}).empty());
    ASSERT_TRUE(w.write({0, TokenType::End, 0}).empty());
  }

  struct Proj {
    Entry<Key<"a_id">,
          Elem<scan::scalar | decode::detail::number<std::uint64_t> | store::assign, noop_encoder>>
        id;
    Field<"z_extra", Elem<decode::skip, noop_encoder>> z_extra;
  };

  Proj proj;
  const auto err = hosq::detail::parse_value<flexbuffers::Reader<>>(proj, raw);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*proj.id, 999U);

  // Truncated buffer is rejected cleanly.
  EXPECT_TRUE(hosq::detail::parse_value<flexbuffers::Reader<>>(proj, raw.substr(0, 2)));
  EXPECT_TRUE(hosq::detail::parse_value<flexbuffers::Reader<>>(proj, ""));
}

TEST(FlexBuffersReader, TypedVectorsShareLayoutAcrossRootAndMapValues) {
  using namespace std::string_view_literals;
  using Values = cursor_test::List<types::Int32>;
  using Tree = Elem<decode::dom | store::assign, encode::dom>;

  struct Row {
    Field<"a", Values> a;
  };

  // Int2, Int3 and Int4 omit the count. VectorInt stores it immediately
  // before the payload. Neither representation has a type table.
  for (const unsigned count : {2u, 3u, 4u}) {
    const std::vector<int> values{-1, 2, 3, 4};
    const std::vector<int> expected(values.begin(), values.begin() + count);
    for (const auto type : {11u, 16u + 3 * (count - 2)}) {
      SCOPED_TRACE(type);
      const auto packed = static_cast<char>(type << 2);
      std::string payload;
      if (type == 11) payload += static_cast<char>(count);
      payload.append("\xff\x02\x03\x04", count);
      const auto root = payload + static_cast<char>(count) + packed + '\x01';
      Values direct;
      ASSERT_FALSE(hosq::detail::parse_value<flexbuffers::Reader<>>(direct, root));
      EXPECT_EQ(direct.value(), expected);
      Tree tree;
      ASSERT_FALSE(hosq::detail::parse_value<flexbuffers::Reader<>>(tree, root));
      ASSERT_EQ(tree.value().size(), count);
      for (unsigned i = 0; i < count; ++i) EXPECT_EQ(tree.value()[i].as<int>(), expected[i]);

      // One key and a map header put the value slot seven bytes after the vector.
      auto map = payload;
      map += "a\0\x01\x03\x01\x01\x01"sv;
      map += static_cast<char>(count + 7);
      map += packed;
      map += "\x02\x24\x01"sv;
      Row row;
      ASSERT_FALSE(hosq::detail::parse_value<flexbuffers::Reader<>>(row, map));
      EXPECT_EQ(*row.a, expected);
      ASSERT_FALSE(hosq::detail::parse_value<flexbuffers::Reader<>>(tree, map));
      ASSERT_EQ(tree.value()["a"].size(), count);
      for (unsigned i = 0; i < count; ++i) EXPECT_EQ(tree.value()["a"][i].as<int>(), expected[i]);
    }
  }
}

TEST(FlexBuffersReader, ContainerHeadersPreserveFailureClassification) {
  using namespace std::string_view_literals;
  auto check = [](std::string_view wire, ErrorCode code, std::string_view detail) -> void {
    flexbuffers::Reader<> reader;
    flexbuffers::Reader<>::state_type state;
    reader.reset(state, wire);
    EXPECT_FALSE(reader.next_token(state));
    EXPECT_EQ(reader.error(state).code, code);
    EXPECT_EQ(reader.error(state).detail, detail);
    EXPECT_TRUE(state.flex_frames.empty());
  };
  check("\x01\x24\x01"sv, ErrorCode::invalid_length, "invalid FlexBuffers map");
  check("\x01\x01\x00\x00\x24\x01"sv, ErrorCode::invalid_length,
        "invalid FlexBuffers map keys vector");
  check("\x00\x03\x00\x00\x24\x01"sv, ErrorCode::invalid_type_marker,
        "invalid FlexBuffers map key width");
  check("\x00\x01\x02\x00\x24\x01"sv, ErrorCode::invalid_length,
        "FlexBuffers map length exceeds buffer");
  check("\x00\x28\x01"sv, ErrorCode::invalid_length, "invalid FlexBuffers vector");
  check("\x02\x00\x28\x01"sv, ErrorCode::invalid_length, "FlexBuffers vector length exceeds buffer");
}

TEST(FlexBuffersReader, VariableSignedArrayBulkAndMixedFallback) {
  struct Doc {
    hosq::Field<"a", cursor_test::List<types::Int32>> a;
  };

  for (const auto low :
       {std::int32_t{-128}, std::int32_t{-32768}, std::numeric_limits<std::int32_t>::min()}) {
    const std::vector<std::int32_t> values{low, -3, -2, -1, 0, 1, 2, 7, 8};
    Doc src;
    *src.a = values;
    std::string raw;
    ASSERT_FALSE(hosq::dump<flexbuffers::Writer<>>(src, raw));
    Doc dst;
    const auto err = hosq::detail::parse_value<flexbuffers::Reader<>>(dst, raw);
    ASSERT_FALSE(err) << err.detail;
    EXPECT_EQ(*dst.a, values);
  }

  std::string raw;
  flexbuffers::Writer<> writer(raw);
  ASSERT_TRUE(writer.write({0, TokenType::ObjectBegin, 0}).empty());
  ASSERT_TRUE(writer.write_string("a"));
  ASSERT_TRUE(writer.write({0, TokenType::ArrayBegin, 0}).empty());
  for (int i = -4; i < 4; ++i) ASSERT_TRUE(writer.write_number(i));
  ASSERT_TRUE(writer.write_number(std::uint32_t{99}));
  ASSERT_TRUE(writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(writer.write({0, TokenType::ObjectEnd, 0}).empty());
  ASSERT_TRUE(writer.write({0, TokenType::End, 0}).empty());
  Doc mixed;
  const auto err = hosq::detail::parse_value<flexbuffers::Reader<>>(mixed, raw);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*mixed.a, (std::vector<std::int32_t>{-4, -3, -2, -1, 0, 1, 2, 3, 99}));
}

TEST(FlexBuffersReader, ShortAndWideSignedArraysPreserveBounds) {
  struct I64 {
    hosq::Field<"a", cursor_test::List<types::Int64>> a;
  };

  struct I32 {
    hosq::Field<"a", cursor_test::List<types::Int32>> a;
  };

  using I = std::int64_t;
  const std::vector<I> values{std::numeric_limits<I>::min(), -1, 0, std::numeric_limits<I>::max()};
  for (unsigned repeat : {1U, 8U}) {
    std::vector<I> wide;
    for (unsigned j = 0; j < repeat; ++j) wide.insert(wide.end(), values.begin(), values.end());
    I64 src;
    *src.a = wide;
    std::string raw;
    ASSERT_FALSE(hosq::dump<flexbuffers::Writer<>>(src, raw));
    I64 dst;
    EXPECT_FALSE(hosq::detail::parse_value<flexbuffers::Reader<>>(dst, raw));
    EXPECT_EQ(*dst.a, wide);
    I32 narrow;
    EXPECT_TRUE(hosq::detail::parse_value<flexbuffers::Reader<>>(narrow, raw));
  }
}

TEST(FlexBuffersReader, NestedRealPairsKeepWidthsTypesAndSiblingLinks) {
  std::string wire;
  flexbuffers::Writer<> writer(wire);
  auto token = [&](TokenType type) -> void {
    ASSERT_TRUE(writer.write({0, type, 0}).empty());
    ASSERT_FALSE(writer.error());
  };
  token(TokenType::ArrayBegin);
  for (double x : {1.5, 0.1}) {
    token(TokenType::ArrayBegin);
    ASSERT_TRUE(writer.write_number(x));
    ASSERT_TRUE(writer.write_number(-0.0));
    token(TokenType::ArrayEnd);
  }
  token(TokenType::ArrayBegin);
  ASSERT_TRUE(writer.write_number(0.1));
  ASSERT_TRUE(writer.write_number(-2));
  token(TokenType::ArrayEnd);
  ASSERT_TRUE(writer.write_number(7));
  token(TokenType::ArrayEnd);
  token(TokenType::End);

  Document<> doc;
  doc.assign(std::string_view(wire));
  ASSERT_FALSE(parse<flexbuffers::Reader<>>(doc));
  const auto root = doc.view();
  ASSERT_EQ(root.size(), 4u);
  EXPECT_EQ(root[0][0].as<double>(), 1.5);
  EXPECT_EQ(root[1][0].as<double>(), 0.1);
  for (auto i : {0, 1}) {
    EXPECT_EQ(root[i].size(), 2u);
    const auto zero = root[i][1].as<double>();
    EXPECT_EQ(zero, 0.0);
    EXPECT_TRUE(std::signbit(zero.value_or(0.0)));
  }
  EXPECT_EQ(root[2][0].as<double>(), 0.1);
  EXPECT_EQ(root[2][1].as<int>(), -2);
  EXPECT_EQ(root[3].as<int>(), 7);

  Document<> shallow;
  shallow.assign(std::string_view(wire));
  EXPECT_TRUE(parse<flexbuffers::Reader<1>>(shallow));
}

TEST(FlexBuffersReader, NestedRealVectorsCheckEveryTagBeforePublishing) {
  // Exercise complete groups of eight tags and the last partial group.
  for (const int mixed : {-1, 7, 8, 16}) {
    SCOPED_TRACE(mixed);
    std::string wire;
    flexbuffers::Writer<> writer(wire);
    auto token = [&](TokenType type) -> void { ASSERT_TRUE(writer.write({0, type, 0}).empty()); };
    token(TokenType::ArrayBegin);
    for (double value : {1.5, 0.1}) {
      token(TokenType::ArrayBegin);
      for (int i = 0; i < 17; ++i) {
        if (i == mixed && value == 0.1) {
          ASSERT_TRUE(writer.write_number(i));
        } else {
          ASSERT_TRUE(writer.write_number(i ? value : -0.0));
        }
      }
      token(TokenType::ArrayEnd);
    }
    token(TokenType::ArrayEnd);
    token(TokenType::End);
    Document<types::Array<types::Array<types::Float64>>> doc;
    doc.assign(wire);
    const auto error = parse<flexbuffers::Reader<>>(doc);
    if (mixed >= 0) {
      EXPECT_EQ(error.code, ErrorCode::type_mismatch);
      EXPECT_FALSE(doc);
      continue;
    }
    ASSERT_FALSE(error);
    const auto rows = doc->value();
    ASSERT_EQ(rows.size(), 2u);
    for (auto row : rows) {
      ASSERT_EQ(row.size(), 17u);
      EXPECT_TRUE(std::signbit(row.front()));
    }
    EXPECT_EQ(rows[0].back(), 1.5);
    EXPECT_EQ(rows[1].back(), 0.1);
  }
}

template <class Text = types::String>
struct FlexText {
  Field<"a", types::Array<Text>> items;
  Field<"m", types::Mapping<types::String, Text>> messages;
  Field<"z", types::Int32> tail;
};

TEST(FlexBuffersReader, TextContainersPreserveViewsAndReplayErrors) {
  using namespace std::string_view_literals;
  std::string wire;
  flexbuffers::Writer<> writer(wire);
  auto token = [&](TokenType type) -> void { ASSERT_TRUE(writer.write({0, type, 0}).empty()); };
  token(TokenType::ObjectBegin);
  ASSERT_TRUE(writer.write_string("a"));
  token(TokenType::ArrayBegin);
  ASSERT_TRUE(writer.write_string(""));
  ASSERT_TRUE(writer.write_string("array"));
  token(TokenType::ArrayEnd);
  ASSERT_TRUE(writer.write_string("m"));
  token(TokenType::ObjectBegin);
  for (auto key : {""sv, "same"sv, "same"sv, "12345678語"sv, "1234567890123456x"sv}) {
    ASSERT_TRUE(writer.write_string(key));
    ASSERT_TRUE(writer.write_string(key.empty() ? ""sv : "a\0b"sv));
  }
  token(TokenType::ObjectEnd);
  ASSERT_TRUE(writer.write_string("z"));
  ASSERT_TRUE(writer.write_number(42));
  token(TokenType::ObjectEnd);
  token(TokenType::End);

  Document<FlexText<>> doc;
  for (int pass = 0; pass < 2; ++pass) {
    doc.reset();
    doc.assign(wire);
    ASSERT_FALSE(parse<flexbuffers::Reader<>>(doc));
    ASSERT_EQ(doc->items->size(), 2u);
    EXPECT_EQ(doc->items->front().data(), nullptr);
    EXPECT_EQ(doc->items->back(), "array");
    const auto& entries = doc->messages.entries();
    ASSERT_EQ(entries.size(), 5u);
    EXPECT_EQ(entries.front().first.data(), nullptr);
    EXPECT_EQ(entries.front().second.data(), nullptr);
    EXPECT_EQ(entries[1].first, "1234567890123456x");
    EXPECT_EQ(entries[2].first, "12345678語");
    EXPECT_EQ(entries[3].first, "same");
    EXPECT_EQ(entries[4].first, "same");
    EXPECT_EQ(entries[4].second, "a\0b"sv);
    EXPECT_EQ(*doc->tail, 42);
  }

  using Validated =
      Elem<scan::scalar | decode::string_source | validate::utf8 | store::assign, encode::value>;
  using Trusted = flexbuffers::Reader<flexbuffers::ParseOption().check_utf8(false)>;
  Document<FlexText<Validated>> reference;
  for (auto text : {"array"sv, "a\0b"sv, "語"sv, "x"sv}) {
    SCOPED_TRACE(text);
    auto bad = wire;
    const auto pos = bad.rfind(text);
    ASSERT_NE(pos, std::string::npos);
    bad[pos] = static_cast<char>(0xff);
    doc.assign(bad);
    reference.assign(bad);
    const auto actual = parse<flexbuffers::Reader<>>(doc);
    const auto expected = parse<flexbuffers::Reader<>>(reference);
    ASSERT_EQ(expected.code, ErrorCode::invalid_utf8);
    EXPECT_EQ(actual.code, expected.code);
    EXPECT_EQ(actual.offset, expected.offset);
    EXPECT_EQ(actual.path, expected.path);
    EXPECT_EQ(actual.detail, expected.detail);
    EXPECT_FALSE(doc);
    doc.assign(bad);
    ASSERT_FALSE(parse<Trusted>(doc));
    if (text == "array" || text == "a\0b"sv) {
      reference.assign(bad);
      EXPECT_EQ(parse<Trusted>(reference).code, ErrorCode::invalid_utf8);
    }
  }
}

TEST(FlexBuffersReader, MixedIntegerTagsContinueAfterSignedQuartet) {
  std::string raw;
  flexbuffers::Writer<> writer(raw);
  ASSERT_TRUE(writer.write({0, TokenType::ObjectBegin, 0}).empty());
  ASSERT_TRUE(writer.write_string("a"));
  ASSERT_TRUE(writer.write({0, TokenType::ArrayBegin, 0}).empty());
  for (int v : {-4, -3, -2, -1}) ASSERT_TRUE(writer.write_number(v));
  ASSERT_TRUE(writer.write_number(std::uint64_t{11}));
  for (int v : {12, 13, 14, 15}) ASSERT_TRUE(writer.write_number(v));
  ASSERT_TRUE(writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(writer.write({0, TokenType::ObjectEnd, 0}).empty());
  ASSERT_TRUE(writer.write({0, TokenType::End, 0}).empty());

  struct Doc {
    hosq::Field<"a", cursor_test::List<types::Int64>> a;
  } doc;

  ASSERT_FALSE(hosq::detail::parse_value<flexbuffers::Reader<>>(doc, raw));
  EXPECT_EQ(*doc.a, (std::vector<std::int64_t>{-4, -3, -2, -1, 11, 12, 13, 14, 15}));
}

TEST(FlexBuffersWriter, BulkSignedArrayMatchesElementwiseWireAtAllWidths) {
  using I = std::int64_t;
  const std::vector<std::vector<I>> cases{
      {},
      {0, -128, 127},
      {-129, 128},
      {-32769, 32768},
      {std::numeric_limits<I>::min(), std::numeric_limits<I>::max()},
      std::vector<I>(256, 1)};
  for (const auto& values : cases) {
    std::string bulk, scalar;
    flexbuffers::Writer<> a(bulk), b(scalar);
    ASSERT_TRUE(a.write_number_array(std::span<const I>(values)));
    ASSERT_TRUE(a.write({0, TokenType::End, 0}).empty());
    ASSERT_TRUE(b.write({0, TokenType::ArrayBegin, 0}).empty());
    for (I v : values) ASSERT_TRUE(b.write_number(v));
    ASSERT_TRUE(b.write({0, TokenType::ArrayEnd, 0}).empty());
    ASSERT_TRUE(b.write({0, TokenType::End, 0}).empty());
    EXPECT_EQ(bulk, scalar);
  }
}

TEST(FlexBuffersWriter, FloatingArraysMatchElementwiseWireWithMixedWidths) {
  auto check = []<class T>(const std::vector<T>& values) -> void {
    std::string bulk, scalar;
    flexbuffers::Writer<> a(bulk), b(scalar);
    ASSERT_TRUE(a.write_number_array(std::span<const T>(values)));
    ASSERT_TRUE(a.write({0, TokenType::End, 0}).empty());
    ASSERT_TRUE(b.write({0, TokenType::ArrayBegin, 0}).empty());
    for (T value : values) ASSERT_TRUE(b.write_number(value));
    ASSERT_TRUE(b.write({0, TokenType::ArrayEnd, 0}).empty());
    ASSERT_TRUE(b.write({0, TokenType::End, 0}).empty());
    EXPECT_EQ(bulk, scalar);
  };
  check(std::vector<double>{});
  check(std::vector<float>{0.0F, -0.0F, 3.5F, std::numeric_limits<float>::infinity()});
  check(std::vector<double>{-0.0, 0.5, 127.0});
  check(std::vector<double>{1.0, 0.1, std::numeric_limits<double>::denorm_min()});
  check(std::vector<double>{std::numeric_limits<double>::max(),
                            std::numeric_limits<double>::quiet_NaN()});
  check(std::vector<double>(2048, -1.25));
}

TEST(FlexBuffersWriter, BinaryBlobRoundTrip) {
  struct BlobDoc {
    hosq::Field<"bin", types::Bytes> bin;
  };

  BlobDoc src;
  *src.bin = BytesValue{
      .value = {std::byte{0xde}, std::byte{0xad}, std::byte{0xbe}, std::byte{0xef}}, .subtype = 0};

  std::string raw;
  ASSERT_FALSE(hosq::dump<flexbuffers::Writer<>>(src, raw));

  BlobDoc dst;
  const auto err = hosq::detail::parse_value<flexbuffers::Reader<>>(dst, raw);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(dst.bin->value, src.bin->value);
}

TEST(FlexBuffersWriter, ReserveLongTypedRecordsPreservesWireAndErrors) {
  struct Row {
    hosq::Field<"name", cursor_test::Text> name;
    hosq::Field<"id", types::Uint64> id;
    hosq::Field<"values", cursor_test::List<types::Int64>> values;
  };

  using Rows =
      cursor_test::List<Elem<scan::object | decode::to<Row> | store::assign, encode::value>>;
  constexpr auto kLimit = std::numeric_limits<std::size_t>::max() - 1;
  const auto encode = []<class W>(const Rows& src) -> auto {
    std::string out;
    const auto writer_error = hosq::dump<W>(src, out);
    return std::pair{out, writer_error};
  };
  for (const std::size_t count : {31u, 32u, 101u}) {
    Rows src;
    auto& rows = *src;
    rows.resize(count);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      *rows[i].name = std::string(4096, 'a') + "日本";
      *rows[i].id = i;
      *rows[i].values = std::vector<std::int64_t>(i % 19, INT64_MIN);
    }
    for (bool malformed : {false, true}) {
      SCOPED_TRACE(count);
      SCOPED_TRACE(malformed);
      if (malformed) (*rows.back().name).push_back(static_cast<char>(0xff));
      const auto [actual, actual_error] = encode.template operator()<flexbuffers::Writer<>>(src);
      const auto [expected, expected_error] =
          encode.template operator()<flexbuffers::Writer<64, kLimit>>(src);
      EXPECT_EQ(actual, expected);
      EXPECT_EQ(actual_error.code, expected_error.code);
      EXPECT_EQ(actual_error.offset, expected_error.offset);
      EXPECT_EQ(actual_error.detail, expected_error.detail);
      EXPECT_EQ(actual_error.path, expected_error.path);
      EXPECT_EQ(actual_error.code, malformed ? ErrorCode::invalid_utf8 : ErrorCode::ok);
    }
  }
}

}  // namespace
