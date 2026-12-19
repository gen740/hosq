#include <gtest/gtest.h>

#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "hosq/format/bson/reader.hh"
#include "hosq/format/bson/writer.hh"
#include "hosq/format/cbor/writer.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/json/writer.hh"
#include "hosq/format/msgpack/reader.hh"
#include "hosq/format/msgpack/writer.hh"
#include "hosq/format/toml/reader.hh"
#include "hosq/format/toml/writer.hh"
#include "hosq/hosq.hh"
#include "support/cursor_values.hh"

namespace {

struct CountingJsonWriter : hosq::json::Writer<> {
  using Writer::Writer;
  std::size_t scalar_writes = 0;

  // This test exercises dispatch to a deliberately hidden base method.
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  auto write(const hosq::WriteRequest& request) -> buffer_type {
    if (request.type == hosq::TokenType::Scalar) ++scalar_writes;
    return Writer::write(request);
  }
};

}  // namespace

template <>
struct hosq::WriterTraits<CountingJsonWriter> : hosq::WriterTraits<hosq::json::Writer<>> {};

namespace hosq::ext {

template <>
struct EncodePipeline<json::Writer<73>, std::remove_cv_t<decltype(encode::value)>>
    : EncodePipeline<json::Writer<72>, std::remove_cv_t<decltype(encode::value)>> {
  using EncodePipeline<json::Writer<72>, std::remove_cv_t<decltype(encode::value)>>::encode;

  static auto encode(const double& value, json::Writer<73>& writer) -> void {
    (void)EncodeValue<json::Writer<73>>{}(value + 1.0, writer);
  }
};

template <>
struct EncodeValue<msgpack::Writer<7, 4096>> {
  template <class T>
  auto operator()(const T&, msgpack::Writer<7, 4096>&) const -> bool {
    return false;
  }
};

template <>
struct EncodePipeline<msgpack::Writer<77>, std::remove_cv_t<decltype(encode::value)>> {
  static auto encode(const int& value, msgpack::Writer<77>& writer) -> void {
    (void)writer.write_number(value + 1);
  }
};

template <>
struct EncodePipeline<msgpack::Writer<78>, std::remove_cv_t<decltype(encode::value)>> {
  static auto encode(const std::string& value, msgpack::Writer<78>& writer) -> void {
    (void)writer.write_string(value + "!");
  }
};

template <>
struct EncodeValue<cbor::Writer<77>> {
  template <class T>
  auto operator()(const T& value, cbor::Writer<77>& writer) const -> bool {
    if constexpr (std::same_as<T, int>)
      return writer.write_number(value + 1);
    else
      return ::hosq::detail::encode_native_value(value, writer);
  }
};

}  // namespace hosq::ext

namespace {

using namespace hosq;
using EC = ErrorCode;
using TT = TokenType;

auto octets(std::initializer_list<unsigned> list) -> std::string {
  std::string out;
  for (auto v : list) out += static_cast<char>(v);
  return out;
}

auto little(std::uint64_t value, unsigned n = 4) -> std::string {
  std::string out;
  for (unsigned i = 0; i < n; ++i) out += static_cast<char>(value >> (8 * i));
  return out;
}

auto document(std::string body) -> std::string { return little(body.size() + 5) + body + '\0'; }

auto member(unsigned type, std::string key, std::string payload) -> std::string {
  return static_cast<char>(type) + key + '\0' + payload;
}

template <class W>
auto token(W& writer, TT type) -> bool {
  (void)writer.write({0, type, 0});
  return writer.error().is_ok();
}

template <class R>
auto valid(std::string_view bytes) -> Error {
  R r;
  typename R::state_type s;
  r.reset(s, bytes);
  while (r.next_token(s))
    if (s.token.type == TT::End) break;
  return r.error(s);
}

template <class T>
struct Slot {
  template <class Input>
  using storage_type = T;

  template <class Context>
  void operator()(Context&) const {}
};
template <class T>
using Leaf = Elem<step<Slot<T>>, encode::value>;
template <class T>
using Number = Elem<scan::scalar | decode::detail::number<T> | store::assign, encode::value>;

using Boolean = Elem<scan::scalar | decode::detail::boolean | store::assign, encode::value>;

struct Child {
  Entry<Key<"n">, Number<int>> n;
};

using ChildValue = Elem<scan::object | decode::to<Child> | store::assign, encode::value>;
using Children =
    Elem<scan::array | decode::detail::collect<scan::object | decode::to<Child>> | store::assign,
         encode::value>;

struct Record {
  Entry<Key<"n">, Number<int>> n;
  Entry<Key<"text">, cursor_test::Text> text;
  Entry<Key<"ok">, Boolean> ok;
  Entry<Key<"items">, Children> items;
  Entry<Key<"meta">, ChildValue> meta;
};

template <class W, class T>
auto expect_wire(const T& value, const std::string& expected) -> void {
  std::string output;
  const auto writer_error = hosq::dump<W>(value, output);
  ASSERT_FALSE(writer_error) << writer_error.detail;
  EXPECT_EQ(output, expected);
}

TEST(EncodeFormats, DirectDocumentsRespectCustomPipelinesAndValueAdapters) {
  Child row;
  *row.n = 41;
  expect_wire<msgpack::Writer<77>>(row, octets({0x81, 0xa1, 'n', 42}));
  expect_wire<cbor::Writer<77>>(row, octets({0xa1, 0x61, 'n', 0x18, 42}));
}

TEST(EncodeFormats, NestedArrayRespectsCustomItemEncoding) {
  struct Values {
    hosq::Field<"a", cursor_test::List<Number<int>>> items;
  } row;

  *row.items = {1, 2};
  expect_wire<msgpack::Writer<77>>(row, octets({0x81, 0xa1, 'a', 0x92, 2, 3}));
  expect_wire<cbor::Writer<77>>(row, octets({0xa1, 0x61, 'a', 0x82, 2, 3}));
}

TEST(EncodeFormats, StringMappingRespectsCustomKeyAndValueEncoding) {
  types::Mapping<cursor_test::Text, cursor_test::Text> pairs;
  pairs.value().emplace_back("a", "b");
  expect_wire<msgpack::Writer<78>>(pairs, octets({0x81, 0xa2, 'a', '!', 0xa2, 'b', '!'}));
}

TEST(EncodeFormats, DerivedJsonWriterReceivesConstantKeyAndStringValue) {
  struct Fields {
    hosq::Field<"name", cursor_test::Text> name;
  } fields;

  *fields.name = "value";
  std::string output;
  CountingJsonWriter writer(output);
  ASSERT_FALSE(hosq::detail::dump_to_writer(fields, writer));
  EXPECT_EQ(writer.scalar_writes, 2u);
  EXPECT_EQ(output, R"({"name":"value"})");
}

TEST(EncodeFormats, WriterBorrowsOwnedStringEvenWhenItIsTheOutput) {
  cursor_test::Text field;
  field.value() = std::string(120, 'a') + "\n";
  const auto original = field.value();
  ASSERT_FALSE(hosq::dump<json::Writer<>>(field, field.value()));
  EXPECT_EQ(field.value(), original + '"' + std::string(120, 'a') + R"(\n")");
}

TEST(EncodeFormats, DerivedJsonWriterReceivesFormattedLiterals) {
  struct Row {
    hosq::Field<"n", types::Int64> n;
    hosq::Field<"b", types::Bool> b;
  } row;

  *row.n = -42;
  *row.b = true;
  std::string output;
  CountingJsonWriter writer(output);
  ASSERT_FALSE(hosq::detail::dump_to_writer(row, writer));
  EXPECT_EQ(writer.scalar_writes, 4u);
  EXPECT_EQ(output, R"({"n":-42,"b":true})");
}

TEST(EncodeFormats, JsonRealPreservesShortestNotationAndTheRealTag) {
  for (const double value : {0.0,
                             -0.0,
                             0.001,
                             -0.000999,
                             0.001001,
                             0.123456,
                             1.000001,
                             -9.00001,
                             10.0001,
                             99.12,
                             100.01,
                             -999.1,
                             9999.999999,
                             std::nextafter(123.456789, 0.0),
                             std::nextafter(123.456789, 124.0),
                             -9999.0,
                             10000.0,
                             100000.0,
                             -100001.0,
                             1000000.5,
                             0x1p53 - 1.0,
                             0x1p53,
                             0x1p53 + 2.0,
                             1e23,
                             1e-6,
                             std::numeric_limits<double>::denorm_min(),
                             std::numeric_limits<double>::max()}) {
    std::array<char, 128> digits{};
    const auto result = std::to_chars(digits.data(), digits.data() + digits.size(), value);
    ASSERT_EQ(result.ec, std::errc{});
    std::string expected(digits.data(), result.ptr);
    if (expected.find_first_of(".eE") == expected.npos) expected += ".0";
    types::Float64 field;
    field.value() = value;
    expect_wire<json::Writer<>>(field, expected);
  }
}

TEST(EncodeFormats, NumericArraysWriteDecimalNumbersAndArraySeparators) {
  using namespace types;
  cursor_test::List<Int64> signed_values;
  signed_values.value() = {INT64_MIN, 0, INT64_MAX};
  expect_wire<json::Writer<>>(signed_values, "[-9223372036854775808,0,9223372036854775807]");
  cursor_test::List<cursor_test::List<Uint64>> nested;
  nested.value() = {{}, {UINT64_MAX}, {}};
  expect_wire<json::Writer<>>(nested, "[[],[18446744073709551615],[]]");
  cursor_test::List<Null> nulls;
  nulls.value() = {nullptr, nullptr};
  expect_wire<json::Writer<>>(nulls, "[null,null]");

  cursor_test::List<Float32> floats;
  floats.value() = {-0.0F, 0.1F};
  expect_wire<json::Writer<>>(floats, "[-0.0,0.10000000149011612]");
  cursor_test::List<Float64> doubles;
  doubles.value() = {0.0,
                     -0.0,
                     0.125,
                     -1.23456,
                     12.34567,
                     -123.45678,
                     1234.56789,
                     -12345.67891,
                     std::numeric_limits<double>::denorm_min(),
                     std::numeric_limits<double>::max()};
  expect_wire<json::Writer<>>(doubles,
                              "[0.0,-0.0,0.125,-1.23456,12.34567,-123.45678,1234.56789,"
                              "-12345.67891,5e-324,1.7976931348623157e+308]");

  std::string output;
  const auto limited_error = hosq::dump<json::Writer<1>>(nested, output);
  EXPECT_TRUE(limited_error);
  EXPECT_EQ(output, "[");
  EXPECT_EQ(limited_error.code, EC::depth_limit_exceeded);
  EXPECT_EQ(limited_error.offset, output.size());
}

TEST(EncodeFormats, FractionArraysPreserveShortestBytesAtRoundingBoundaries) {
  cursor_test::List<types::Float64> numbers;
  std::string expected = "[";
  auto append_neighborhood = [&](double center) -> auto {
    for (double value : {std::nextafter(center, 0.0), center, std::nextafter(center, INFINITY)}) {
      for (double number : {value, -value}) {
        std::array<char, 64> buffer{};
        const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), number);
        ASSERT_EQ(result.ec, std::errc{});
        const std::string_view text(buffer.data(), result.ptr);
        if (!numbers.value().empty()) expected += ',';
        expected += text;
        if (text.find_first_of(".eE") == text.npos) expected += ".0";
        numbers.value().push_back(number);
      }
    }
  };
  for (int exponent = -10; exponent <= 52; ++exponent)
    append_neighborhood(std::ldexp(1.0, exponent));
  for (int exponent = -4; exponent <= 16; ++exponent) append_neighborhood(std::pow(10.0, exponent));
  // Halfway between decimal candidates, with even and odd lower digits.
  append_neighborhood(0x1.974p-10);
  append_neighborhood(0x1.bdcp-10);
  expected += ']';
  expect_wire<json::Writer<>>(numbers, expected);
}

TEST(EncodeFormats, NonfiniteArrayElementsPreserveTheWrittenPrefix) {
  // RFC 8259 section 6 excludes these values. The error offset and preserved
  // bytes are part of the Writer contract.
  for (double bad :
       {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()}) {
    for (std::size_t valid_count : {0u, 1u, 2048u}) {
      cursor_test::List<types::Float64> values;
      values.value().assign(valid_count, 0.5);
      values.value().push_back(bad);
      values.value().push_back(1.0);
      std::string expected = "prefix[";
      for (std::size_t i = 0; i < valid_count; ++i) {
        if (i) expected += ',';
        expected += "0.5";
      }
      std::string output = "prefix";
      const auto writer_error = hosq::dump<json::Writer<>>(values, output);
      EXPECT_TRUE(writer_error);
      EXPECT_EQ(writer_error.code, EC::unsupported_type);
      EXPECT_EQ(writer_error.offset, expected.size());
      EXPECT_EQ(output, expected);
    }
  }
}

TEST(EncodeFormats, NumericArraysHonorElementPipelinesAndDerivedWriters) {
  using Adjusted =
      Elem<step<Slot<int>>, Pipeline<[](int n) -> auto { return n + 10; }>{} | encode::value>;
  cursor_test::List<Adjusted> adjusted;
  adjusted.value() = {-4, 2};
  expect_wire<json::Writer<>>(adjusted, "[6,12]");
  cursor_test::List<types::Uint32> plain;
  plain.value() = {4, 2};
  std::string output;
  CountingJsonWriter writer(output);
  ASSERT_FALSE(hosq::detail::dump_to_writer(plain, writer));
  EXPECT_EQ(output, "[4,2]");
  EXPECT_EQ(writer.scalar_writes, 2u);

  cursor_test::List<types::Float64> reals;
  reals.value() = {-1.0, 2.5};
  expect_wire<json::Writer<73>>(reals, "[0.0,3.5]");
}

TEST(EncodeFormats, MixedRealRecordArraysPreserveBytesAndErrors) {
  struct Row {
    hosq::Optional<"samples", cursor_test::List<types::Float64>> samples;
    hosq::Optional<"small", cursor_test::List<types::Float32>> small;
  };

  static_assert(json::compact_detail::is_record<json::Writer<>, Row>());
  static_assert(!json::compact_detail::is_record<toml::Writer<>, Row>());
  Leaf<std::vector<Row>> rows;
  rows.value().resize(128);
  for (auto& row : rows.value()) {
    *row.samples = {-0.0, 1.0, 1.0 / 7.0, std::numeric_limits<double>::denorm_min()};
    *row.small = {0.0f, -2.5f, 0.1f};
  }
  auto compare = [&](EC expected) -> auto {
    std::string ordinary = "prefix", batch = ordinary;
    json::Writer ref(ordinary);
    ASSERT_TRUE(token(ref, TT::ArrayBegin));
    for (const auto& row : rows.value())
      if (!ext::EncodeValue<decltype(ref)>{}(row, ref)) break;
    if (!ref.error()) {
      ASSERT_TRUE(token(ref, TT::ArrayEnd));
      ASSERT_TRUE(token(ref, TT::End));
    }
    const auto result = hosq::dump<json::Writer<>>(rows, batch);
    EXPECT_EQ(result.code, expected);
    EXPECT_EQ(ref.error().code, expected);
    EXPECT_EQ(result.offset, ref.error().offset);
    EXPECT_EQ(batch, ordinary);
  };
  (*rows.value()[0].samples).reset();
  (*rows.value()[1].small).emplace();
  (*rows.value()[63].samples).emplace(2000, 1.5);
  compare(EC::ok);
  auto& samples = *rows.value()[64].samples;
  if (!samples) FAIL() << "expected samples in row 64";
  samples->push_back(std::numeric_limits<double>::quiet_NaN());
  compare(EC::unsupported_type);

  rows.value().resize(1);
  *rows.value()[0].samples = {-1.0, 2.5};
  (*rows.value()[0].small).reset();
  expect_wire<json::Writer<73>>(rows, R"([{"samples":[0.0,3.5]}])");
}

TEST(EncodeFormats, RecordArrayCanAppendToAStringInALaterRow) {
  struct Row {
    hosq::Field<"name", cursor_test::Text> name;
  };

  Leaf<std::vector<Row>> rows;
  rows.value().resize(2);
  *rows.value()[0].name = std::string(150, 'x');
  *rows.value()[1].name = "tail";
  auto& output = *rows.value()[1].name;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(rows, output));
  EXPECT_EQ(output, R"(tail[{"name":")" + std::string(150, 'x') + R"("},{"name":"tail"}])");
}

TEST(EncodeFormats, PlainRecordArraysMatchTokenWritesAcrossFallbacks) {
  struct Row {
    hosq::Field<"id", types::Uint64> id;
    hosq::Optional<"name", cursor_test::Text> name;
    hosq::Field<"score", types::Float64> score;
    hosq::Field<"ok", types::Bool> ok;
  };

  Leaf<std::vector<Row>> rows;
  rows.value().resize(130);
  for (std::size_t i = 0; i < rows.value().size(); ++i) {
    auto& row = rows.value()[i];
    *row.id = i;
    *row.name = "alice";
    *row.score = 0.125;
    *row.ok = false;
  }
  auto compare = [&](EC expected) -> auto {
    std::string tokens = "prefix", output = "prefix";
    json::Writer reference(tokens);
    ASSERT_TRUE(token(reference, TT::ArrayBegin));
    for (const Row& row : rows.value())
      if (!ext::EncodeValue<decltype(reference)>{}(row, reference)) break;
    if (reference.error().is_ok()) {
      ASSERT_TRUE(token(reference, TT::ArrayEnd));
      ASSERT_TRUE(token(reference, TT::End));
    }
    const auto result = hosq::dump<json::Writer<>>(rows, output);
    ASSERT_EQ(result.code, expected);
    EXPECT_EQ(result.code, reference.error().code);
    EXPECT_EQ(result.offset, reference.error().offset);
    EXPECT_EQ(output, tokens);
  };
  rows.value()[64] = Row{};  // All fields omitted, with more rows following.
  auto& middle = rows.value()[65];
  *middle.name = std::string(32769, 'a');
  compare(EC::ok);
  *middle.name = "line\n日";
  compare(EC::ok);
  (*middle.name).reset();
  compare(EC::ok);
  *middle.name = std::string(97, 'a') + octets({0xc0, 0xaf});
  compare(EC::invalid_utf8);
  *middle.name = "alice";
  *middle.score = std::numeric_limits<double>::infinity();
  compare(EC::unsupported_type);

  std::string output = "prefix";
  const auto limited_error = hosq::dump<json::Writer<1>>(rows, output);
  EXPECT_TRUE(limited_error);
  EXPECT_EQ(output, "prefix[");
  EXPECT_EQ(limited_error.code, EC::depth_limit_exceeded);
  EXPECT_EQ(limited_error.offset, output.size());
}

struct IncrementStoredField {
  template <class Context>
  auto operator()(int value, Context& ctx) const -> int {
    ++ctx.arg();
    return value + 1;
  }
};

TEST(EncodeFormats, RecordArraySnapshotsRowsWithMutableCustomFieldPipelines) {
  using Field = Elem<step<Slot<int>>, step<IncrementStoredField> | encode::value>;

  struct Row {
    Entry<Key<"n">, Field> n;
  };

  Leaf<std::vector<Row>> rows;
  rows.value().resize(1);
  *rows.value()[0].n = 41;
  expect_wire<json::Writer<>>(rows, R"([{"n":42}])");
  EXPECT_EQ(*rows.value()[0].n, 41);
}

TEST(EncodeFormats, WriterEscapesAtBlockBoundaries) {
  for (std::size_t i = 0; i < 40; ++i) {
    const std::string prefix(i, 'a');
    cursor_test::Text field;
    field.value() = prefix + "日\n" + prefix + "\x7f" + prefix + "\"" + prefix;
    expect_wire<json::Writer<>>(
        field, '"' + prefix + R"(日\n)" + prefix + R"(\u007f)" + prefix + R"(\")" + prefix + '"');
  }
}

struct StringRow {
  hosq::Field<"a", cursor_test::Text> a;
  hosq::Field<"b", cursor_test::Text> b;
};

TEST(EncodeFormats, RecordStringsKeepEveryByteAcrossBlockBoundaries) {
  Leaf<std::vector<StringRow>> rows;
  std::string expected = "[";
  auto add = [&](std::string a, std::string b, const std::string& escaped_a,
                 const std::string& escaped_b) -> auto {
    if (!rows.value().empty()) expected += ',';
    expected += R"({"a":")" + escaped_a + R"(","b":")" + escaped_b + R"("})";
    auto& row = rows.value().emplace_back();
    *row.a = std::move(a);
    *row.b = std::move(b);
  };
  for (std::size_t length : {15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u}) {
    std::string plain;
    constexpr std::string_view printable = " !#AZ[]az}~";
    for (std::size_t i = 0; i < length; ++i) plain += printable[i % printable.size()];
    add(plain, plain, plain, plain);
    for (std::size_t i = 0; i < length; ++i) {
      std::string text = plain, escaped = plain;
      text[i] = '\n';
      escaped.replace(i, 1, R"(\n)");
      add(plain, text, plain, escaped);
    }
  }
  std::string controls;
  for (int c = 0; c < 32; ++c) controls += static_cast<char>(c);
  const std::string escaped_controls =
      R"(\u0000\u0001\u0002\u0003\u0004\u0005\u0006\u0007\b\t\n\u000b\f\r\u000e\u000f)"
      R"(\u0010\u0011\u0012\u0013\u0014\u0015\u0016\u0017\u0018\u0019\u001a\u001b\u001c\u001d\u001e\u001f)";
  add(controls, "\"\\/\x7f¢日😀", escaped_controls, R"(\"\\/\u007f¢日😀)");
  const auto boundaries =
      octets({0xc2, 0x80, 0xdf, 0xbf, 0xe0, 0xa0, 0x80, 0xed, 0x9f, 0xbf, 0xee, 0x80,
              0x80, 0xef, 0xbf, 0xbf, 0xf0, 0x90, 0x80, 0x80, 0xf4, 0x8f, 0xbf, 0xbf});
  add(boundaries, "", boundaries, "");
  const std::string long_string(5000, '\0');
  std::string expanded;
  for (std::size_t i = 0; i < long_string.size(); ++i) expanded += R"(\u0000)";
  add(long_string, "", expanded, "");
  add("after", "last", "after", "last");
  expected += ']';
  expect_wire<json::Writer<>>(rows, expected);
}

TEST(EncodeFormats, InvalidUtf8InEitherRecordStringPreservesTheTokenPrefix) {
  Leaf<std::vector<StringRow>> rows;
  rows.value().resize(3);
  for (auto& row : rows.value()) {
    *row.a = "日\n";
    *row.b = "ok";
  }
  for (const std::string& invalid :
       {octets({0xc1, 0xbf}), octets({0xe0, 0x9f, 0xbf}), octets({0xf0, 0x8f, 0xbf, 0xbf}),
        octets({0xf4, 0x90, 0x80, 0x80}), octets({0xf5, 0x80, 0x80, 0x80}), octets({0xc2, 0x41}),
        octets({0xe1, 0x80, 0x41}), octets({0xf1, 0x80, 0x80, 0x41}),
        octets({0x80}) + std::string(32, 'x'),
        std::string(15, 'x') + octets({0xed, 0xa0, 0x80}) + "tail",
        std::string(32, 'x') + octets({0xf0, 0x9f})}) {
    for (bool first_field : {true, false}) {
      auto& field = first_field ? *rows.value()[1].a : *rows.value()[1].b;
      auto saved = field;
      field = invalid;
      std::string tokens = "prefix", output = tokens;
      json::Writer reference(tokens);
      ASSERT_TRUE(token(reference, TT::ArrayBegin));
      ASSERT_TRUE(ext::EncodeValue<decltype(reference)>{}(rows.value()[0], reference));
      ASSERT_FALSE(ext::EncodeValue<decltype(reference)>{}(rows.value()[1], reference));
      const auto result = hosq::dump<json::Writer<>>(rows, output);
      EXPECT_TRUE(result);
      const std::string expected = R"(prefix[{"a":"日\n","b":"ok"},{)" +
                                   std::string(first_field ? R"("a":)" : R"("a":"日\n","b":)");
      EXPECT_EQ(output, expected);
      EXPECT_EQ(output, tokens);
      EXPECT_EQ(result.code, EC::invalid_utf8);
      EXPECT_EQ(result.code, reference.error().code);
      EXPECT_EQ(result.offset, expected.size());
      EXPECT_EQ(result.offset, reference.error().offset);
      field = std::move(saved);
    }
  }
}

TEST(EncodeFormats, WriterPreservesEscapesInConstantKeysAndValues) {
  struct Fields {
    hosq::Field<"", cursor_test::Text> empty;
    hosq::Field<"a\0b", cursor_test::Text> nul;
    hosq::Field<"\x7f日本語\n\"\\", cursor_test::Text> escaped;
  } fields;

  *fields.empty = "";
  *fields.nul = std::string("\x01\b\t\n\f\r\0", 7);
  *fields.escaped = "日本語/\x7f";
  expect_wire<json::Writer<>>(
      fields, R"({"":"","a\u0000b":"\u0001\b\t\n\f\r\u0000","\u007f日本語\n\"\\":"日本語/\u007f"})");
}

TEST(EncodeFormats, WriterCanReadStringFromItsGrowingOutput) {
  std::string out(256, 'a');
  out.resize(out.capacity(), 'a');
  out.back() = '\n';
  const auto original = out;

  Leaf<std::string_view> value;
  value.value() = out;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(value, out));
  EXPECT_EQ(out, original + '"' + original.substr(0, original.size() - 1) + R"(\n")");
}

TEST(EncodeFormats, InvalidUtf8AfterEscapeWritesNoKeyOrValuePrefix) {
  std::string out;
  json::Writer writer(out);
  ASSERT_TRUE(token(writer, TT::ObjectBegin));
  const std::string bad("ascii\n\xc0\xaf");
  EXPECT_FALSE(ext::EncodeValue<decltype(writer)>{}(bad, writer));
  EXPECT_EQ(out, "{");
  EXPECT_EQ(writer.error().code, EC::invalid_utf8);
  EXPECT_EQ(writer.error().offset, 1u);
}

TEST(EncodeFormats, OmitAbsentDistinguishesMissingNullAndFalse) {
  using Nullable = Leaf<std::variant<std::nullptr_t, bool>>;

  struct Patch {
    hosq::Optional<"x", Nullable> x;
  } patch;

  expect_wire<json::Writer<>>(patch, "{}");
  expect_wire<bson::Writer<>>(patch, document(""));
  expect_wire<msgpack::Writer<>>(patch, octets({0x80}));
  expect_wire<toml::Writer<>>(patch, "");

  (*patch.x).emplace(nullptr);
  expect_wire<json::Writer<>>(patch, R"({"x":null})");
  expect_wire<bson::Writer<>>(patch, document(member(0x0a, "x", "")));
  expect_wire<msgpack::Writer<>>(patch, octets({0x81, 0xa1, 'x', 0xc0}));
  std::string output;
  const auto writer_error = hosq::dump<toml::Writer<>>(patch, output);
  EXPECT_TRUE(writer_error);
  EXPECT_EQ(writer_error.code, EC::unsupported_type);

  (*patch.x).emplace(false);
  expect_wire<json::Writer<>>(patch, R"({"x":false})");
  expect_wire<bson::Writer<>>(patch, document(member(0x08, "x", octets({0}))));
  expect_wire<msgpack::Writer<>>(patch, octets({0x81, 0xa1, 'x', 0xc2}));
  expect_wire<toml::Writer<>>(patch, "\"x\" = false\n");
}

TEST(EncodeFormats, SemanticPipelineWorksWithExistingJsonWriter) {
  Child c;
  *c.n = 42;
  std::string out;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(c, out));
  EXPECT_EQ(out, "{\"n\":42}");
  Leaf<std::string> text;
  text.value() = "a\n\"\\";
  std::string strings;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(text, strings));
  EXPECT_EQ(strings, "\"a\\n\\\"\\\\\"");
}

TEST(EncodeFormats, ElemTupleUsesArraySchema) {
  struct Pair {
    Number<int> a;
    Number<int> b;
  };

  Pair pair;
  pair.a.value() = 1;
  pair.b.value() = 2;
  std::string out;
  ASSERT_FALSE(hosq::dump<msgpack::Writer<>>(pair, out));
  EXPECT_EQ(out, octets({0x92, 1, 2}));
}

TEST(MessagePackWriter, IntegerWidthTransitionsMatchSpecification) {
  const std::vector<std::pair<std::uint64_t, std::string>> unsigned_cases{
      {0, octets({0})},
      {127, octets({127})},
      {128, octets({0xcc, 128})},
      {255, octets({0xcc, 255})},
      {256, octets({0xcd, 1, 0})},
      {65535, octets({0xcd, 255, 255})},
      {65536, octets({0xce, 0, 1, 0, 0})},
      {0xffffffffULL, octets({0xce, 255, 255, 255, 255})},
      {0x100000000ULL, octets({0xcf, 0, 0, 0, 1, 0, 0, 0, 0})},
      {std::numeric_limits<std::uint64_t>::max(),
       octets({0xcf, 255, 255, 255, 255, 255, 255, 255, 255})}};
  for (const auto& [value, expected] : unsigned_cases) {
    std::string out;
    msgpack::Writer w(out);
    ASSERT_TRUE(w.write_number(value));
    ASSERT_TRUE(token(w, TT::End));
    EXPECT_EQ(out, expected);
  }
  const std::vector<std::pair<std::int64_t, std::string>> signed_cases{
      {-1, octets({255})},
      {-32, octets({0xe0})},
      {-33, octets({0xd0, 0xdf})},
      {-128, octets({0xd0, 0x80})},
      {-129, octets({0xd1, 255, 0x7f})},
      {-32768, octets({0xd1, 0x80, 0})},
      {-32769, octets({0xd2, 255, 255, 0x7f, 255})},
      {std::numeric_limits<std::int32_t>::min(), octets({0xd2, 0x80, 0, 0, 0})},
      {-2147483649LL, octets({0xd3, 255, 255, 255, 255, 0x7f, 255, 255, 255})},
      {std::numeric_limits<std::int64_t>::min(), octets({0xd3, 0x80, 0, 0, 0, 0, 0, 0, 0})}};
  for (const auto& [value, expected] : signed_cases) {
    std::string out;
    msgpack::Writer w(out);
    ASSERT_TRUE(w.write_number(value));
    ASSERT_TRUE(token(w, TT::End));
    EXPECT_EQ(out, expected);
  }
}

TEST(MessagePackWriter, FloatBooleanNilAndBinaryHaveDistinctWireTypes) {
  std::string out;
  msgpack::Writer w(out);
  ASSERT_TRUE(token(w, TT::ArrayBegin));
  ASSERT_TRUE(w.write_number(1.5f));
  ASSERT_TRUE(w.write_number(1.5));
  ASSERT_TRUE(w.write_boolean(true));
  ASSERT_TRUE(w.write_boolean(false));
  ASSERT_TRUE(w.write_null());
  const auto binary = octets({0, 255});
  ASSERT_TRUE(w.write_binary(BytesView::from_string_view(binary)));
  ASSERT_TRUE(token(w, TT::ArrayEnd));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, octets({0x96, 0xca, 0x3f, 0xc0, 0,    0,    0xcb, 0x3f, 0xf8, 0, 0,
                         0,    0,    0,    0,    0xc3, 0xc2, 0xc0, 0xc4, 2,    0, 255}));
  EXPECT_TRUE(valid<msgpack::Reader<>>(out).is_ok());
}

TEST(MessagePackWriter, StringLengthTransitionsMatchSpecification) {
  for (auto n : {0u, 31u, 32u, 255u, 256u, 65535u, 65536u}) {
    std::string out;
    msgpack::Writer w(out);
    ASSERT_TRUE(w.write_string(std::string(n, 'a')));
    ASSERT_TRUE(token(w, TT::End));
    std::string header;
    if (n <= 31)
      header = octets({0xa0 + n});
    else if (n <= 255)
      header = octets({0xd9, n});
    else if (n <= 65535)
      header = octets({0xda, n >> 8, n & 255});
    else
      header = octets({0xdb, 0, 1, 0, 0});
    EXPECT_EQ(out, header + std::string(n, 'a'));
    EXPECT_TRUE(valid<msgpack::Reader<>>(out).is_ok());
  }
}

TEST(MessagePackWriter, ArrayCountTransitionsAndNestedBackpatching) {
  for (auto n : {0u, 15u, 16u, 65535u, 65536u}) {
    std::string out;
    msgpack::Writer w(out);
    ASSERT_TRUE(token(w, TT::ArrayBegin));
    for (unsigned i = 0; i < n; ++i) ASSERT_TRUE(w.write_number(0));
    ASSERT_TRUE(token(w, TT::ArrayEnd));
    ASSERT_TRUE(token(w, TT::End));
    const auto header = n <= 15      ? octets({0x90 + n})
                        : n <= 65535 ? octets({0xdc, n >> 8, n & 255})
                                     : octets({0xdd, 0, 1, 0, 0});
    EXPECT_EQ(out, header + std::string(n, 0));
  }
  std::string out;
  msgpack::Writer w(out);
  ASSERT_TRUE(token(w, TT::ArrayBegin));
  ASSERT_TRUE(token(w, TT::ObjectBegin));
  ASSERT_TRUE(w.write_string("k"));
  ASSERT_TRUE(token(w, TT::ArrayBegin));
  for (int i = 0; i < 16; ++i) ASSERT_TRUE(w.write_number(i));
  ASSERT_TRUE(token(w, TT::ArrayEnd));
  ASSERT_TRUE(token(w, TT::ObjectEnd));
  ASSERT_TRUE(w.write_number(42));
  ASSERT_TRUE(token(w, TT::ArrayEnd));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, octets({0x92, 0x81, 0xa1}) + "k" + octets({0xdc, 0, 16, 0,  1,  2,  3,  4,  5, 6, 7,
                                                            8,    9, 10, 11, 12, 13, 14, 15, 42}));
}

TEST(MessagePackWriter, MapCountsContainerKeysAndExtensions) {
  for (auto n : {0u, 15u, 16u}) {
    std::string out;
    msgpack::Writer w(out);
    ASSERT_TRUE(token(w, TT::ObjectBegin));
    for (unsigned i = 0; i < n; ++i) {
      ASSERT_TRUE(w.write_number(i));
      ASSERT_TRUE(w.write_null());
    }
    ASSERT_TRUE(token(w, TT::ObjectEnd));
    ASSERT_TRUE(token(w, TT::End));
    EXPECT_EQ(static_cast<unsigned char>(out[0]), n <= 15 ? 0x80 + n : 0xde);
    EXPECT_TRUE(valid<msgpack::Reader<>>(out).is_ok());
  }
  std::string out;
  msgpack::Writer w(out);
  ASSERT_TRUE(token(w, TT::ObjectBegin));
  ASSERT_TRUE(token(w, TT::ArrayBegin));
  ASSERT_TRUE(w.write_number(1));
  ASSERT_TRUE(token(w, TT::ArrayEnd));
  ASSERT_TRUE(w.write_boolean(true));
  ASSERT_TRUE(token(w, TT::ObjectEnd));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, octets({0x81, 0x91, 1, 0xc3}));
  for (auto n : {0u, 1u, 2u, 3u, 4u, 8u, 16u, 256u}) {
    const std::string payload(n, 'x');
    std::string encoded;
    msgpack::Writer ew(encoded);
    ASSERT_TRUE(ew.write_extension(7, BytesView::from_string_view(payload)));
    ASSERT_TRUE(token(ew, TT::End));
    EXPECT_TRUE(valid<msgpack::Reader<>>(encoded).is_ok());
    if (n == 3) EXPECT_EQ(encoded, octets({0xc7, 3, 7}) + payload);
    if (n == 4) EXPECT_EQ(encoded, octets({0xd6, 7}) + payload);
  }
}

TEST(BsonWriter, KnownHelloWorldEncodingAndIntegerTypes) {
  std::string out;
  bson::Writer w(out);
  ASSERT_TRUE(token(w, TT::ObjectBegin));
  ASSERT_TRUE(w.write_string("hello"));
  ASSERT_TRUE(w.write_string("world"));
  ASSERT_TRUE(token(w, TT::ObjectEnd));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, octets({22, 0, 0, 0, 2}) + "hello" + '\0' + little(6) + "world" + octets({0, 0}));
  std::string numbers;
  bson::Writer n(numbers);
  ASSERT_TRUE(token(n, TT::ObjectBegin));
  ASSERT_TRUE(n.write_string("i"));
  ASSERT_TRUE(n.write_number(42));
  ASSERT_TRUE(n.write_string("l"));
  ASSERT_TRUE(n.write_number(std::int64_t{42}));
  ASSERT_TRUE(n.write_string("u"));
  ASSERT_TRUE(n.write_number(std::uint32_t{0xffffffff}));
  ASSERT_TRUE(token(n, TT::ObjectEnd));
  ASSERT_TRUE(token(n, TT::End));
  EXPECT_EQ(numbers, document(member(16, "i", little(42)) + member(18, "l", little(42, 8)) +
                              member(18, "u", little(0xffffffff, 8))));
}

TEST(BsonWriter, NestedArrayIndexesAndScalarPayloadSizes) {
  std::string out;
  bson::Writer w(out);
  ASSERT_TRUE(token(w, TT::ObjectBegin));
  ASSERT_TRUE(w.write_string("items"));
  ASSERT_TRUE(token(w, TT::ArrayBegin));
  ASSERT_TRUE(w.write_number(1));
  ASSERT_TRUE(w.write_number(2));
  ASSERT_TRUE(token(w, TT::ArrayEnd));
  ASSERT_TRUE(w.write_string("s"));
  ASSERT_TRUE(w.write_string(std::string("a\0b", 3)));
  ASSERT_TRUE(w.write_string("b"));
  ASSERT_TRUE(w.write_boolean(true));
  ASSERT_TRUE(w.write_string("z"));
  ASSERT_TRUE(w.write_null());
  const auto bytes = octets({0, 255});
  ASSERT_TRUE(w.write_string("bin"));
  ASSERT_TRUE(w.write_binary(BytesView::from_string_view(bytes)));
  ASSERT_TRUE(token(w, TT::ObjectEnd));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, document(member(4, "items",
                                 document(member(16, "0", little(1)) + member(16, "1", little(2)))) +
                          member(2, "s", little(4) + std::string("a\0b\0", 4)) +
                          member(8, "b", octets({1})) + member(10, "z", "") +
                          member(5, "bin", little(2) + octets({0, 0, 255}))));
  EXPECT_TRUE(valid<bson::Reader<>>(out).is_ok());
}

TEST(BsonWriter, RootKeyAndUint64ConstraintsAreErrors) {
  std::string out;
  bson::Writer w(out);
  EXPECT_FALSE(w.write_number(42));
  EXPECT_EQ(w.error().code, EC::unsupported_type);
  std::string array;
  bson::Writer aw(array);
  EXPECT_FALSE(token(aw, TT::ArrayBegin));
  EXPECT_EQ(aw.error().code, EC::unsupported_type);
  std::string keys;
  bson::Writer kw(keys);
  ASSERT_TRUE(token(kw, TT::ObjectBegin));
  EXPECT_FALSE(kw.write_string(std::string("a\0b", 3)));
  EXPECT_EQ(kw.error().code, EC::invalid_token);
  std::string range;
  bson::Writer rw(range);
  ASSERT_TRUE(token(rw, TT::ObjectBegin));
  ASSERT_TRUE(rw.write_string("x"));
  EXPECT_FALSE(rw.write_number(std::numeric_limits<std::uint64_t>::max()));
  EXPECT_EQ(rw.error().code, EC::out_of_range);
}

TEST(TomlWriter, QuotesKeysStringsAndPreservesFloatType) {
  std::string out;
  toml::Writer w(out);
  ASSERT_TRUE(token(w, TT::ObjectBegin));
  ASSERT_TRUE(w.write_string("a.b\n\""));
  ASSERT_TRUE(w.write_string("x\n\"\\"));
  ASSERT_TRUE(w.write_string("f"));
  ASSERT_TRUE(w.write_number(1.0));
  ASSERT_TRUE(w.write_string("z"));
  ASSERT_TRUE(w.write_number(-0.0));
  ASSERT_TRUE(token(w, TT::ObjectEnd));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, "\"a.b\\n\\\"\" = \"x\\n\\\"\\\\\"\n\"f\" = 1.0\n\"z\" = -0.0\n");
  EXPECT_TRUE(valid<toml::Reader<>>(out).is_ok());
}

TEST(TomlWriter, InlineTablesAndArraysOfTablesAreEquivalentValues) {
  Record data;
  *data.n = 42;
  *data.text = "plain";
  *data.ok = true;
  *data.meta->n = -7;
  std::string out;
  ASSERT_FALSE(hosq::dump<toml::Writer<>>(data, out));
  EXPECT_EQ(out,
            "\"n\" = 42\n\"text\" = \"plain\"\n\"ok\" = true\n\"items\" = "
            "[]\n\"meta\" = {\"n\" = -7}\n");
  data.items->resize(2);
  *(*data.items)[0].n = 1;
  *(*data.items)[1].n = 2;
  std::string second;
  ASSERT_FALSE(hosq::dump<toml::Writer<>>(data, second));
  EXPECT_NE(second.find("\"items\" = [{\"n\" = 1}, {\"n\" = 2}]"), std::string::npos);
}

TEST(TomlWriter, DuplicateKeysNullBinaryAndRootArraysAreRejected) {
  std::string out;
  toml::Writer w(out);
  ASSERT_TRUE(token(w, TT::ObjectBegin));
  ASSERT_TRUE(w.write_string("x"));
  ASSERT_TRUE(w.write_number(1));
  EXPECT_FALSE(w.write_string("x"));
  EXPECT_EQ(w.error().code, EC::duplicate_member);
  std::string null;
  toml::Writer nw(null);
  EXPECT_FALSE(nw.write_null());
  EXPECT_EQ(nw.error().code, EC::unsupported_type);
  std::string binary;
  toml::Writer bw(binary);
  EXPECT_FALSE(bw.write_binary(BytesView::from_string_view("")));
  EXPECT_EQ(bw.error().code, EC::unsupported_type);
  std::string array;
  toml::Writer aw(array);
  EXPECT_FALSE(token(aw, TT::ArrayBegin));
  EXPECT_EQ(aw.error().code, EC::unsupported_type);
  std::string range;
  toml::Writer rw(range);
  ASSERT_TRUE(token(rw, TT::ObjectBegin));
  ASSERT_TRUE(rw.write_string("x"));
  EXPECT_FALSE(rw.write_number(std::numeric_limits<std::uint64_t>::max()));
  EXPECT_EQ(rw.error().code, EC::out_of_range);
}

TEST(EncodeFormats, NonFiniteAndExtremeFloatRoundTrips) {
  for (double value :
       {0.1, -0.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max(),
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()}) {
    struct FloatDoc {
      Entry<Key<"x">, Number<double>> x;
    };

    FloatDoc doc;
    *doc.x = value;
    auto verify = [&]<class W, class R>() -> auto {
      std::string out;
      ASSERT_FALSE(hosq::dump<W>(doc, out));
      FloatDoc decoded;
      ASSERT_TRUE(hosq::detail::decode_into<R>(decoded, out).is_ok());
      if (std::isnan(value))
        EXPECT_TRUE(std::isnan(*decoded.x));
      else {
        EXPECT_EQ(*decoded.x, value);
        EXPECT_EQ(std::signbit(*decoded.x), std::signbit(value));
      }
    };
    verify.template operator()<msgpack::Writer<>, msgpack::Reader<>>();
    verify.template operator()<bson::Writer<>, bson::Reader<>>();
    verify.template operator()<toml::Writer<>, toml::Reader<>>();
  }
}

TEST(EncodeFormats, OptionalVariantAndMapStorageAreExplicit) {
  Leaf<std::optional<int>> value;
  std::string out;
  const auto w_error = hosq::dump<msgpack::Writer<>>(value, out);
  EXPECT_TRUE(w_error);
  EXPECT_EQ(w_error.code, EC::invalid_object_state);
  value.value() = 42;
  std::string second;
  ASSERT_FALSE(hosq::dump<msgpack::Writer<>>(value, second));
  EXPECT_EQ(second, octets({42}));
  Leaf<std::variant<int, std::string>> choice;
  choice.value() = std::string("a");
  std::string variant;
  ASSERT_FALSE(hosq::dump<msgpack::Writer<>>(choice, variant));
  EXPECT_EQ(variant, octets({0xa1}) + "a");
  Map<std::vector<std::string>, std::vector<int>> map;
  map.keys() = {"x"};
  map.values() = {1, 2};
  std::string mismatch;
  msgpack::Writer mw(mismatch);
  EXPECT_FALSE(ext::EncodeValue<decltype(mw)>{}(map, mw));
  EXPECT_EQ(mw.error().code, EC::size_mismatch);
  map.keys() = {"x", "y"};
  std::string valid_map;
  msgpack::Writer vm(valid_map);
  ASSERT_TRUE(ext::EncodeValue<decltype(vm)>{}(map, vm));
  ASSERT_TRUE(token(vm, TT::End));
  EXPECT_EQ(valid_map, octets({0x82, 0xa1}) + "x" + octets({1, 0xa1}) + "y" + octets({2}));
  Map<int, int> scratch;
  std::string unsupported;
  msgpack::Writer uw(unsupported);
  EXPECT_FALSE(ext::EncodeValue<decltype(uw)>{}(scratch, uw));
  EXPECT_EQ(uw.error().code, EC::unsupported_type);
}

template <class W>
void state_checks() {
  std::string out;
  W writer(out);
  ASSERT_TRUE(token(writer, TT::ObjectBegin));
  auto buffer = writer.write({1, TT::Scalar, 1});
  ASSERT_EQ(buffer.size(), 1u);
  buffer[0] = 'x';
  EXPECT_FALSE(token(writer, TT::ObjectEnd));
  EXPECT_EQ(writer.error().code, EC::invalid_state);
  const auto first = writer.error();
  EXPECT_FALSE(writer.commit(1));
  EXPECT_EQ(writer.error().code, first.code);
  std::string wrong;
  W ww(wrong);
  ASSERT_TRUE(token(ww, TT::ObjectBegin));
  EXPECT_FALSE(token(ww, TT::ArrayEnd));
  EXPECT_EQ(ww.error().code, EC::invalid_state);
  std::string finished;
  W fw(finished);
  ASSERT_TRUE(token(fw, TT::ObjectBegin));
  ASSERT_TRUE(token(fw, TT::ObjectEnd));
  ASSERT_TRUE(token(fw, TT::End));
  EXPECT_FALSE(fw.write_string("later"));
  EXPECT_EQ(fw.error().code, EC::invalid_state);
}

TEST(EncodeFormats, WriterStateAndFirstErrorAreRetained) {
  state_checks<msgpack::Writer<>>();
  state_checks<bson::Writer<>>();
  state_checks<toml::Writer<>>();
}

TEST(EncodeFormats, StringReservationLengthAndCommitAreChecked) {
  std::string out;
  msgpack::Writer w(out);
  auto buffer = w.write({.length = 3, .type = TT::Scalar, .context = 1});
  ASSERT_EQ(buffer.size(), 3u);
  buffer[0] = 'a';
  buffer[1] = 'b';
  ASSERT_TRUE(w.commit(2));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out, octets({0xa2}) + "ab");
  std::string bad;
  msgpack::Writer bw(bad);
  (void)bw.write({.length = 2, .type = TT::Scalar, .context = 1});
  EXPECT_FALSE(bw.commit(3));
  EXPECT_EQ(bw.error().code, EC::invalid_state);
  std::string number;
  msgpack::Writer nw(number);
  (void)nw.write({.length = 2, .type = TT::Scalar, .context = 2});
  EXPECT_EQ(nw.error().code, EC::invalid_token);
  std::string huge;
  bson::Writer hw(huge);
  (void)hw.write({.length = 0x7fffffffULL, .type = TT::Scalar, .context = 1});
  EXPECT_EQ(hw.error().code, EC::output_too_large);
  std::string larger;
  msgpack::Writer lw(larger);
  (void)lw.write({.length = 0x100000000ULL, .type = TT::Scalar, .context = 1});
  EXPECT_EQ(lw.error().code, EC::output_too_large);
}

TEST(EncodeFormats, DepthOutputAndUtf8LimitsAreChecked) {
  std::string out;
  msgpack::Writer<1> w(out);
  ASSERT_TRUE(token(w, TT::ArrayBegin));
  EXPECT_FALSE(token(w, TT::ObjectBegin));
  EXPECT_EQ(w.error().code, EC::depth_limit_exceeded);
  std::string bson;
  bson::Writer<1> bw(bson);
  ASSERT_TRUE(token(bw, TT::ObjectBegin));
  ASSERT_TRUE(bw.write_string("x"));
  EXPECT_FALSE(token(bw, TT::ObjectBegin));
  EXPECT_EQ(bw.error().code, EC::depth_limit_exceeded);
  std::string toml;
  toml::Writer<1> tw(toml);
  ASSERT_TRUE(token(tw, TT::ObjectBegin));
  ASSERT_TRUE(tw.write_string("x"));
  EXPECT_FALSE(token(tw, TT::ArrayBegin));
  EXPECT_EQ(tw.error().code, EC::depth_limit_exceeded);
  std::string minimal;
  msgpack::Writer<1, 1> one(minimal);
  ASSERT_TRUE(token(one, TT::ArrayBegin));
  ASSERT_TRUE(token(one, TT::ArrayEnd));
  ASSERT_TRUE(token(one, TT::End));
  EXPECT_EQ(minimal, octets({0x90}));
  std::string limited;
  bson::Writer<64, 4> limit(limited);
  ASSERT_TRUE(token(limit, TT::ObjectBegin));
  EXPECT_FALSE(token(limit, TT::ObjectEnd));
  EXPECT_EQ(limit.error().code, EC::output_too_large);
  std::string text;
  toml::Writer<64, 4> textlimit(text);
  ASSERT_TRUE(token(textlimit, TT::ObjectBegin));
  EXPECT_FALSE(textlimit.write_string("long key"));
  EXPECT_EQ(textlimit.error().code, EC::output_too_large);
  const auto invalid = octets({0xc0, 0xaf});
  auto check = [&]<class W>() -> auto {
    std::string bytes;
    W writer(bytes);
    ASSERT_TRUE(token(writer, TT::ObjectBegin));
    EXPECT_FALSE(writer.write_string(invalid));
    EXPECT_EQ(writer.error().code, EC::invalid_utf8);
  };
  check.template operator()<msgpack::Writer<>>();
  check.template operator()<bson::Writer<>>();
  check.template operator()<toml::Writer<>>();
}

TEST(EncodeFormats, AliasedStringInputsRemainSafeDuringOutputGrowth) {
  std::string out = std::string(100, 'a');
  msgpack::Writer w(out);
  ASSERT_TRUE(w.write_string(w.output()));
  ASSERT_TRUE(token(w, TT::End));
  EXPECT_EQ(out.substr(100), octets({0xd9, 100}) + std::string(100, 'a'));
  std::string body;
  bson::Writer bw(body);
  ASSERT_TRUE(token(bw, TT::ObjectBegin));
  ASSERT_TRUE(bw.write_string("x"));
  const auto old = std::string(bw.output());
  ASSERT_TRUE(bw.write_string(bw.output()));
  ASSERT_TRUE(token(bw, TT::ObjectEnd));
  ASSERT_TRUE(token(bw, TT::End));
  EXPECT_EQ(body, document(member(2, "x", little(old.size() + 1) + old + '\0')));
}

TEST(EncodeFormats, UnsupportedValuesAndPrecisionLossAreErrors) {
  struct Unknown {
    int n = 1;
  };

  Leaf<Unknown> value;
  std::string out;
  const auto w_error = hosq::dump<msgpack::Writer<>>(value, out);
  EXPECT_TRUE(w_error);
  EXPECT_EQ(w_error.code, EC::unsupported_type);
  Leaf<const char*> string;
  string.value() = nullptr;
  std::string null;
  EXPECT_EQ(hosq::dump<msgpack::Writer<>>(string, null).code, EC::invalid_object_state);
  if constexpr (std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits) {
    std::string loss;
    msgpack::Writer lw(loss);
    EXPECT_FALSE(lw.write_number(1.0L + std::numeric_limits<long double>::epsilon()));
    EXPECT_EQ(lw.error().code, EC::out_of_range);
  }
}

TEST(EncodeFormats, ReaderOnlyNoopFieldsCannotSilentlyShiftMemberValues) {
  using ReaderOnly = Elem<scan::scalar | decode::detail::number<int> | store::assign, noop_encoder>;

  struct Only {
    Entry<Key<"a">, ReaderOnly> a;
    Entry<Key<"b">, ReaderOnly> b;
  };

  Only value;
  auto verify = [&]<class W>() -> auto {
    std::string out;
    const auto writer_error = hosq::dump<W>(value, out);
    EXPECT_TRUE(writer_error);
    EXPECT_EQ(writer_error.code, EC::unsupported_type);
  };
  verify.template operator()<msgpack::Writer<>>();
  verify.template operator()<bson::Writer<>>();
  verify.template operator()<toml::Writer<>>();
}

TEST(EncodeFormats, EmptyBinaryAndInitialOutputLimitsAreChecked) {
  std::string out;
  msgpack::Writer writer(out);
  ASSERT_TRUE(writer.write_binary(BytesView{nullptr, 0}));
  ASSERT_TRUE(token(writer, TT::End));
  EXPECT_EQ(out, octets({0xc4, 0}));
  std::string existing = "too long";
  toml::Writer<64, 1> limited(existing);
  EXPECT_EQ(limited.error().code, EC::output_too_large);
  std::string data;
  bson::Writer bw(data);
  (void)bw.write({.length = 0x7ffffffeULL, .type = TT::Scalar, .context = 1});
  EXPECT_EQ(bw.error().code, EC::unsupported_type);
}

TEST(EncodeFormats, FailedWriterExtensionCannotReportEncodeSuccess) {
  Leaf<int> value;
  value.value() = 42;
  std::string output;
  const auto writer_error = (hosq::dump<msgpack::Writer<7, 4096>>(value, output));
  EXPECT_TRUE(writer_error);
  EXPECT_EQ(writer_error.code, EC::write_failed);
  EXPECT_TRUE(output.empty());
}

auto fixture(std::string_view name) -> std::string {
  std::ifstream input(std::string(HOSQ_FIXTURE_DIR) + "/" + std::string(name), std::ios::binary);
  if (!input) throw std::runtime_error("cannot open fixture: " + std::string(name));
  return {std::istreambuf_iterator<char>(input), {}};
}

void expect_fixture(const Record& value, std::string_view text) {
  EXPECT_EQ(*value.n, 42);
  EXPECT_EQ(*value.text, text);
  EXPECT_TRUE(*value.ok);
  ASSERT_EQ(value.items->size(), 2u);
  EXPECT_EQ(*(*value.items)[0].n, 1);
  EXPECT_EQ(*(*value.items)[1].n, 2);
  EXPECT_EQ(*value.meta->n, -7);
}

template <class R, class W>
void fixture_roundtrip(std::string_view name, std::string_view invalid) {
  const auto input = fixture(name);
  Record first;
  ASSERT_TRUE(hosq::detail::decode_into<R>(first, input).is_ok());
  expect_fixture(first, "日本語");
  // Include escapes and embedded NULs in the round trip.
  using namespace std::string_literals;
  *first.text = "a\n\"\\😀\0z\0"s;
  std::string output;
  const auto writer_error = hosq::dump<W>(first, output);
  ASSERT_FALSE(writer_error) << writer_error.detail;
  Record second;
  ASSERT_TRUE(hosq::detail::decode_into<R>(second, output).is_ok());
  expect_fixture(second, *first.text);
  Record rejected;
  const auto bad = fixture(invalid);
  EXPECT_FALSE(hosq::detail::decode_into<R>(rejected, bad).is_ok());
}

TEST(FileSmoke, JsonDecodeEncodeDecode) {
  fixture_roundtrip<json::Reader<>, json::Writer<>>("record.json", "invalid.json");
}

TEST(FileSmoke, MessagePackDecodeEncodeDecode) {
  fixture_roundtrip<msgpack::Reader<>, msgpack::Writer<>>("record.msgpack", "invalid.msgpack");
}

TEST(FileSmoke, BsonDecodeEncodeDecode) {
  fixture_roundtrip<bson::Reader<>, bson::Writer<>>("record.bson", "invalid.bson");
}

TEST(FileSmoke, TomlDecodeEncodeDecode) {
  fixture_roundtrip<toml::Reader<>, toml::Writer<>>("record.toml", "invalid.toml");
}

}  // namespace
