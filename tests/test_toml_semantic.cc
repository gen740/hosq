#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "hosq/format/toml/reader.hh"
#include "hosq/format/toml/writer.hh"
#include "hosq/hosq.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;

TEST(TomlWriter, PrettyTablesKeepParentAssignmentsInScope) {
  struct Port {
    Field<"port", types::Int64> port;
  };

  struct Device {
    Field<"net.work", Port> network;
    Field<"id", types::Int64> id;
  };

  struct Config {
    Field<"devices", types::Array<Device>> devices;
    Field<"enabled", types::Bool> enabled;
  };

  using Pretty = toml::Writer<toml::WriterOptions{.pretty = true}>;
  auto check = []<class T>(Document<T>& doc) -> void {
    doc.assign(R"(devices = [{ "net.work" = {port=80}, id=1 }, { "net.work" = {port=443}, id=2 }]
enabled = true
)");
    ASSERT_FALSE(parse<toml::Reader<>>(doc));
    std::string out;
    ASSERT_FALSE(dump<Pretty>(doc, out));
    EXPECT_EQ(out, R"(enabled = true

[[devices]]
id = 1

[devices."net.work"]
port = 80

[[devices]]
id = 2

[devices."net.work"]
port = 443
)");
    Document<Config> copy;
    copy.assign(out);
    ASSERT_FALSE(parse<toml::Reader<>>(copy));
    ASSERT_EQ(copy->devices->size(), 2u);
    EXPECT_EQ(*(*copy->devices)[1].network.port, 443);
  };
  Document<Config> typed;
  Document<> dom;
  check(typed);
  check(dom);
}

TEST(TomlWriter, PrettyPreservesMixedArraysEmptyTablesAndOutputLimit) {
  constexpr auto pretty = toml::WriterOptions{.pretty = true};
  Document<> doc;
  doc.assign("m = [1, { x = 2 }]\na = []\nb = {}\n");
  ASSERT_FALSE(parse<toml::Reader<>>(doc));
  constexpr std::string_view expected = "m = [1, {x = 2}]\na = []\n\n[b]\n";
  std::string out;
  ASSERT_FALSE((dump<toml::Writer<pretty, expected.size()>>(doc, out)));
  EXPECT_EQ(out, expected);
  out.clear();
  EXPECT_EQ((dump<toml::Writer<pretty, expected.size() - 1>>(doc, out)).code,
            ErrorCode::output_too_large);
  EXPECT_LT(out.size(), expected.size());
}

template <class Value>
struct TemporalDocument {
  Entry<Key<"value">, Value> value;
};

template <class Value>
auto decode_temporal(TemporalDocument<Value>& document, std::string_view text) -> Error {
  return hosq::detail::parse_value<toml::Reader<>>(document,
                                                   std::string("value = ") + std::string(text));
}

template <class Value>
void expect_round_trip(std::string_view text, std::string_view canonical) {
  TemporalDocument<Value> document;
  ASSERT_TRUE(decode_temporal(document, text).is_ok()) << text;
  std::string output;
  const auto writer_error = hosq::dump<toml::Writer<>>(document, output);
  ASSERT_FALSE(writer_error) << writer_error.detail;
  EXPECT_EQ(output, std::string("\"value\" = ") + std::string(canonical) + '\n');
  TemporalDocument<Value> decoded;
  ASSERT_TRUE(hosq::detail::parse_value<toml::Reader<>>(decoded, output).is_ok());
  EXPECT_EQ(*decoded.value, *document.value);
}

TEST(TomlSemantic, InlineBasicStringFlushAndFallbackKeepCallerState) {
  namespace strings = hosq::toml::string_codec;
  // An escaped quote followed by a long run crosses the local output chunk.
  const std::string body = R"(a\"b)" + std::string(512, 'x');
  const std::string text = "key = \"" + body + R"(\\z")";
  strings::Cursor cursor{.input = text, .pos = 6};
  std::string out = "prior:";
  ASSERT_TRUE(strings::try_basic_string(cursor, out));
  EXPECT_EQ(out, "prior:a\"b" + std::string(512, 'x') + "\\z");
  EXPECT_EQ(cursor.pos, text.size());
  EXPECT_FALSE(cursor.verbatim);

  // A later escape is valid TOML but outside the fast subset. A prior
  // flush must not leak partial data or advance the cursor before fallback.
  const std::string unicode = "key = \"" + body + R"(\u0041")";
  strings::Cursor retry{.input = unicode, .pos = 6};
  out = "prior:";
  EXPECT_FALSE(strings::try_basic_string(retry, out));
  EXPECT_EQ(out, "prior:");
  EXPECT_EQ(retry.pos, 6U);
  EXPECT_TRUE(retry.failure.is_ok());
  ASSERT_TRUE(strings::parse(retry, &out));
  EXPECT_EQ(out, "prior:a\"b" + std::string(512, 'x') + "A");
}

TEST(TomlSemantic, DirectDomMatchesIndexedContainersAndDiagnostics) {
  using Reader = toml::Reader<>;
  for (const std::string_view input : {
           "a = [ {}, [], # α\r\n { x = [true, false,] }, ]\r\nb = 1 # end",
           R"(n = [-9223372036854775808, +9223372036854775807, 184467440737095516160.0, +1e-2])",
           R"(n = [18446744073709551616e-18, -0.125, 1.25E+2, +0.0])",
           "n = 18446744073709551616",
           "n = -9223372036854775809",
           "n = [1., 2]",
           "n = 1.e2",
           "n = 1.25e+",
           "n = 1.25x",
           R"("a" = { name = "line\nbreak", values = [1, 2] })",
           "a = [{x=1}]\n[b]\nx = 'indexed'\n",
           R"(a = { "key\n" = 1, "key\u000A" = 2 })",
           R"(a = "first\nvalue"
b = "bad\q")",
           R"(a = ["hello\tworld", "a\\b", "\u0022"])",
           "a = \"valid\\tfirst\"\nb = \"invalid\xff\"\n",
           "a = \"valid\\tfirst\"\nb = [1 2]\n",
           R"(a = { x = 1, "\u0078" = 2 })",
           "a = [1, 2, # comment\r]",
           "a = { x = 1, }",
           "a = true\rb = 2",
           "a = [1e+, 2]",
       }) {
    SCOPED_TRACE(input);
    Document<> direct;
    direct.assign(input);
    const auto actual = parse<Reader>(direct);
    Elem<decode::dom | store::assign, encode::dom> indexed;
    const auto expected = hosq::detail::decode_into<Reader>(indexed, input);
    ASSERT_EQ(actual.code, expected.code);
    EXPECT_EQ(actual.offset, expected.offset);
    EXPECT_EQ(actual.detail, expected.detail);
    EXPECT_EQ(actual.path, expected.path);
    if (!actual) EXPECT_EQ(direct.view(), indexed.value().view());
  }
}

TEST(TomlSemantic, IndexedDomResumesAtTheNextSibling) {
  struct Record {
    Entry<Key<"payload">, Elem<scan::object | decode::dom | store::once, encode::dom>> payload;
    Entry<Key<"rows">, Elem<scan::array | decode::dom | store::once, encode::dom>> rows;
    Field<"tail", types::Int64> tail;
  };

  constexpr std::string_view input =
      "payload = { name = 'first', children = [{id=1}, {id=2}] }\n"
      "rows = [ {}, {id = 3}, [] ]\n"
      "tail = 4\n";
  Record record;
  ASSERT_FALSE(hosq::detail::decode_into<toml::Reader<>>(record, input));
  EXPECT_EQ(record.payload->view()["children"][1]["id"], 2);
  ASSERT_EQ(record.rows->size(), 3U);
  EXPECT_EQ(record.rows->view()[1]["id"], 3);
  EXPECT_EQ(*record.tail, 4);
}

TEST(TomlSemantic, FourNativeDateTimeCategoriesRoundTrip) {
  expect_round_trip<types::LocalDate>("2000-02-29", "2000-02-29");
  expect_round_trip<types::LocalTime>("07:32:00.123456789", "07:32:00.123456789");
  expect_round_trip<types::LocalDateTime>("1979-05-27 07:32:00.123400", "1979-05-27T07:32:00.1234");
  expect_round_trip<types::OffsetDateTime>("1979-05-27t07:32:00z", "1979-05-27T07:32:00Z");
}

TEST(TomlSemantic, OffsetAndUnknownZeroArePreserved) {
  for (const std::string_view offset : {"+05:45", "-07:00", "+23:59", "-23:59", "-00:00"}) {
    const std::string text = "1979-05-27T07:32:00" + std::string(offset);
    expect_round_trip<types::OffsetDateTime>(text, text);
  }
  TemporalDocument<types::OffsetDateTime> document;
  ASSERT_TRUE(decode_temporal(document, "1979-05-27T07:32:00-00:00").is_ok());
  EXPECT_EQ(document.value->offset_minutes, 0);
  EXPECT_TRUE(document.value->negative_zero_offset);
  ASSERT_TRUE(decode_temporal(document, "1979-05-27T07:32:00+05:45").is_ok());
  EXPECT_EQ(document.value->offset_minutes, 345);
  EXPECT_FALSE(document.value->negative_zero_offset);
}

TEST(TomlSemantic, LeapSecondIsRetainedWithoutCoercingToInstant) {
  expect_round_trip<types::LocalTime>("23:59:60.5", "23:59:60.5");
  expect_round_trip<types::LocalDateTime>("2016-12-31T23:59:60", "2016-12-31T23:59:60");
  expect_round_trip<types::OffsetDateTime>("2016-12-31T23:59:60Z", "2016-12-31T23:59:60Z");
  TemporalDocument<types::Instant> instant;
  EXPECT_EQ(decode_temporal(instant, "2016-12-31T23:59:60Z").code, ErrorCode::conversion_error);
  EXPECT_EQ(decode_temporal(instant, "2016-12-31T23:59:59-00:00").code, ErrorCode::conversion_error);
}

TEST(TomlSemantic, NativeCategoriesDoNotImplicitlyConvert) {
  const std::array<std::string_view, 4> forms = {"1979-05-27", "07:32:00", "1979-05-27T07:32:00",
                                                 "1979-05-27T07:32:00Z"};
  for (unsigned i = 0; i < 4; ++i) {
    TemporalDocument<types::LocalDate> date;
    TemporalDocument<types::LocalTime> time;
    TemporalDocument<types::LocalDateTime> local;
    TemporalDocument<types::OffsetDateTime> offset;
    EXPECT_EQ(decode_temporal(date, forms[i]).is_ok(), i == 0);
    EXPECT_EQ(decode_temporal(time, forms[i]).is_ok(), i == 1);
    EXPECT_EQ(decode_temporal(local, forms[i]).is_ok(), i == 2);
    EXPECT_EQ(decode_temporal(offset, forms[i]).is_ok(), i == 3);
    TemporalDocument<types::Instant> instant;
    EXPECT_EQ(decode_temporal(instant, forms[i]).is_ok(), i == 3);
    TemporalDocument<cursor_test::Text> text;
    EXPECT_EQ(decode_temporal(text, forms[i]).code, ErrorCode::type_mismatch);
  }
}

TEST(TomlSemantic, QuotedDateTimesRemainText) {
  TemporalDocument<types::LocalDate> date;
  TemporalDocument<types::LocalTime> time;
  TemporalDocument<types::LocalDateTime> local;
  TemporalDocument<types::OffsetDateTime> offset;
  TemporalDocument<types::Instant> instant;
  EXPECT_EQ(decode_temporal(date, "\"1979-05-27\"").code, ErrorCode::type_mismatch);
  EXPECT_EQ(decode_temporal(time, "'07:32:00'").code, ErrorCode::type_mismatch);
  EXPECT_EQ(decode_temporal(local, "\"1979-05-27T07:32:00\"").code, ErrorCode::type_mismatch);
  EXPECT_EQ(decode_temporal(offset, "\"1979-05-27T07:32:00Z\"").code, ErrorCode::type_mismatch);
  EXPECT_EQ(decode_temporal(instant, "\"1979-05-27T07:32:00Z\"").code, ErrorCode::type_mismatch);
  TemporalDocument<cursor_test::Text> text;
  ASSERT_TRUE(decode_temporal(text, "\"1979-05-27T07:32:00Z\"").is_ok());
  EXPECT_EQ(*text.value, "1979-05-27T07:32:00Z");
}

TEST(TomlSemantic, NanosecondPrecisionNeverSilentlyTruncates) {
  expect_round_trip<types::LocalTime>("00:00:00.000000001000", "00:00:00.000000001");
  expect_round_trip<types::LocalTime>("00:00:00.999999999", "00:00:00.999999999");
  expect_round_trip<types::LocalDateTime>("1970-01-01T00:00:00.123456789000",
                                          "1970-01-01T00:00:00.123456789");
  expect_round_trip<types::OffsetDateTime>("1970-01-01T00:00:00.123456789000Z",
                                           "1970-01-01T00:00:00.123456789Z");
  TemporalDocument<types::LocalTime> time;
  TemporalDocument<types::LocalDateTime> local;
  TemporalDocument<types::OffsetDateTime> offset;
  TemporalDocument<types::Instant> instant;
  EXPECT_EQ(decode_temporal(time, "00:00:00.1234567891").code, ErrorCode::conversion_error);
  EXPECT_EQ(decode_temporal(local, "1970-01-01T00:00:00.1234567891").code,
            ErrorCode::conversion_error);
  EXPECT_EQ(decode_temporal(offset, "1970-01-01T00:00:00.1234567891Z").code,
            ErrorCode::conversion_error);
  EXPECT_EQ(decode_temporal(instant, "1970-01-01T00:00:00.1234567891Z").code,
            ErrorCode::conversion_error);
}

TEST(TomlSemantic, InvalidDatesAndBrokenInputAreRejected) {
  for (const std::string_view text : {"1900-02-29",
                                      "2001-02-29",
                                      "2000-02-30",
                                      "2000-00-01",
                                      "2000-13-01",
                                      "2000-01-00",
                                      "2000-01-32",
                                      "-001-01-01",
                                      "10000-01-01",
                                      "24:00:00",
                                      "12:60:00",
                                      "12:00:61",
                                      "1:00:00",
                                      "12:00",
                                      "12:00:00.",
                                      "2000-01-01T00:00:00+24:00",
                                      "2000-01-01T00:00:00+00:60",
                                      "2000-01-01T00:00:00+0000",
                                      "2000-01-01TT00:00:00Z",
                                      "2000-01-01T00:00:00Zjunk"}) {
    TemporalDocument<types::OffsetDateTime> document;
    EXPECT_FALSE(decode_temporal(document, text).is_ok()) << text;
  }
  expect_round_trip<types::LocalDate>("0000-02-29", "0000-02-29");
  expect_round_trip<types::LocalDate>("9999-12-31", "9999-12-31");
}

TEST(TomlSemantic, InstantRequiresExplicitOffsetAndWritesUtc) {
  TemporalDocument<types::Instant> document;
  ASSERT_TRUE(decode_temporal(document, "1970-01-01T01:30:00.000000001+01:30").is_ok());
  EXPECT_EQ(*document.value, (InstantValue{0, 1}));
  expect_round_trip<types::Instant>("1970-01-01T01:30:00.000000001+01:30",
                                    "1970-01-01T00:00:00.000000001Z");
  expect_round_trip<types::Instant>("1969-12-31T23:59:59.999999999Z",
                                    "1969-12-31T23:59:59.999999999Z");
  expect_round_trip<types::Instant>("0000-01-01T00:00:00Z", "0000-01-01T00:00:00Z");
  expect_round_trip<types::Instant>("9999-12-31T23:59:59Z", "9999-12-31T23:59:59Z");
}

template <class Value>
void expect_invalid_write(const Value& value) {
  std::string output;
  toml::Writer writer(output);
  writer.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
  ASSERT_TRUE(writer.write_string("value"));
  const auto prefix = output;
  EXPECT_FALSE(writer.write_semantic(value));
  EXPECT_EQ(writer.error().code, ErrorCode::out_of_range);
  EXPECT_EQ(output, prefix);
}

TEST(TomlSemantic, WriterValidatesTemporalFieldsBeforeAppending) {
  expect_invalid_write(LocalDateValue{.year = 2001, .month = 2, .day = 29});
  expect_invalid_write(LocalDateValue{.year = -1, .month = 1, .day = 1});
  expect_invalid_write(LocalDateValue{.year = 10000, .month = 1, .day = 1});
  expect_invalid_write(LocalTimeValue{.hour = 24, .minute = 0, .second = 0, .nanoseconds = 0});
  expect_invalid_write(LocalTimeValue{.hour = 0, .minute = 60, .second = 0, .nanoseconds = 0});
  expect_invalid_write(LocalTimeValue{.hour = 0, .minute = 0, .second = 61, .nanoseconds = 0});
  expect_invalid_write(
      LocalTimeValue{.hour = 0, .minute = 0, .second = 0, .nanoseconds = 1'000'000'000});
  expect_invalid_write(
      LocalDateTimeValue{.date = {.year = 2000, .month = 1, .day = 1},
                         .time = {.hour = 0, .minute = 0, .second = 61, .nanoseconds = 0}});
  expect_invalid_write(
      OffsetDateTimeValue{.local = {}, .offset_minutes = 1440, .negative_zero_offset = false});
  expect_invalid_write(
      OffsetDateTimeValue{.local = {}, .offset_minutes = -1440, .negative_zero_offset = false});
  expect_invalid_write(
      OffsetDateTimeValue{.local = {}, .offset_minutes = 1, .negative_zero_offset = true});
  expect_invalid_write(InstantValue{.seconds = 0, .nanoseconds = 1'000'000'000});
  expect_invalid_write(
      InstantValue{.seconds = std::numeric_limits<std::int64_t>::min(), .nanoseconds = 0});
  expect_invalid_write(
      InstantValue{.seconds = std::numeric_limits<std::int64_t>::max(), .nanoseconds = 0});
  expect_invalid_write(InstantValue{.seconds = -62167219201LL, .nanoseconds = 0});
  expect_invalid_write(InstantValue{.seconds = 253402300800LL, .nanoseconds = 0});
}

TEST(TomlSemantic, TemporalValuesRespectRootKeyAndOutputLimits) {
  std::string root;
  toml::Writer root_writer(root);
  EXPECT_FALSE(root_writer.write_semantic(LocalDateValue{}));
  EXPECT_EQ(root_writer.error().code, ErrorCode::unsupported_type);

  std::string key;
  toml::Writer key_writer(key);
  key_writer.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
  EXPECT_FALSE(key_writer.write_semantic(LocalDateValue{}));
  EXPECT_EQ(key_writer.error().code, ErrorCode::type_mismatch);

  TemporalDocument<types::LocalDate> document;
  std::string limited;
  const auto limited_writer_error = (hosq::dump<toml::Writer<64, 15>>(document, limited));
  EXPECT_TRUE(limited_writer_error);
  EXPECT_EQ(limited_writer_error.code, ErrorCode::output_too_large);
  EXPECT_LE(limited.size(), 15u);
}

TEST(TomlSemantic, TypedIntegerArrayKeepsShuffledKeysAndNextToken) {
  struct Doc {
    hosq::Field<"array", cursor_test::List<types::Int32>> array;
    hosq::Field<"enabled", types::Bool> enabled;
    hosq::Field<"label", cursor_test::Text> label;
  };

  Doc doc;
  ASSERT_TRUE(
      hosq::detail::parse_value<toml::Reader<>>(doc,
                                                "enabled = true\narray = [ -2147483648, # min\n"
                                                "0x12, 1_000, +4, 2147483647, ]\nlabel = 'ok'")
          .is_ok());

  EXPECT_EQ((*doc.array),
            (std::vector<std::int32_t>{std::numeric_limits<std::int32_t>::min(), 18, 1000, 4,
                                       std::numeric_limits<std::int32_t>::max()}));
  EXPECT_TRUE(*doc.enabled);
  EXPECT_EQ(*doc.label, "ok");

  Doc empty;
  ASSERT_TRUE(hosq::detail::parse_value<toml::Reader<>>(
                  empty, "enabled = false\narray = []\nlabel = 'empty'")
                  .is_ok());

  EXPECT_TRUE(empty.array->empty());
  EXPECT_EQ(*empty.label, "empty");
}

TEST(TomlSemantic, TypedIntegerArrayFallbackKeepsExactErrors) {
  TemporalDocument<cursor_test::List<types::Int32>> range;
  const auto overflow = decode_temporal(range, "[1, 2147483648]");
  EXPECT_EQ(overflow.code, ErrorCode::out_of_range);
  EXPECT_EQ(overflow.offset, 12U);
  EXPECT_EQ(overflow.detail, "numeric conversion would lose range or precision");

  TemporalDocument<cursor_test::List<types::Int32>> category;
  const auto floating = decode_temporal(category, "[1, 2.0]");
  EXPECT_EQ(floating.code, ErrorCode::type_mismatch);
  EXPECT_EQ(floating.offset, 12U);
  EXPECT_EQ(floating.detail, "expected integer category");

  TemporalDocument<cursor_test::List<types::Uint32>> unsigned_integer;
  const auto negative = decode_temporal(unsigned_integer, "[1, -2]");
  EXPECT_EQ(negative.code, ErrorCode::out_of_range);
  EXPECT_EQ(negative.offset, 12U);
}

template <class Id>
struct FlatRow {
  Id id;
  hosq::Default<"label", cursor_test::Text> label{""};
  hosq::Default<"values", cursor_test::List<types::Int32>> values{{}};
};

template <class Row>
struct FlatDocument {
  hosq::Default<"version", cursor_test::Text> version{""};
  Entry<Key<"rows">,
        Elem<scan::array | decode::detail::collect<scan::object | decode::to<Row>> | store::assign,
             encode::value>>
      rows;
};

using PlainRows = FlatDocument<FlatRow<hosq::Field<"id", types::Int32>>>;
using FlatReader = toml::Reader<>;

template <class T>
concept CanPrepareToml = requires(FlatReader& r, FlatReader::state_type& s, std::string_view input) {
  ext::EntryInput<FlatReader>{}.template prepare_document<T>(r, s, input);
};

struct ObserveInt {
  auto operator()(int value) const -> int { return value; }
};

using CustomId =
    hosq::Entry<hosq::Key<"id">,
                Elem<scan::scalar | decode::detail::number<int> | step<ObserveInt> | store::assign,
                     encode::value>>;
static_assert(CanPrepareToml<PlainRows>);
static_assert(!CanPrepareToml<FlatDocument<FlatRow<CustomId>>>);

TEST(TomlSemantic, FlatTableArrayStreamsWithoutIndexedEvents) {
  constexpr std::string_view input =
      "version = \"v2\"\r\n"
      "[[ rows ]] # free key order\r\n"
      "label = 'first'\r\n"
      "values = [0x12, # use the ordinary number grammar\r\n"
      "  -2147483648, +5, 1_000,]\r\n"
      "id = 19\r\n"
      "[[rows]]\r\n"
      "id = 7\r\n"
      "values = []\r\n"
      "label = \"a\\tb\"";
  FlatReader r;
  FlatReader::state_type state;
  ASSERT_TRUE(ext::EntryInput<FlatReader>{}.prepare_document<PlainRows>(r, state, input));
  EXPECT_TRUE(state.nodes.empty());
  EXPECT_TRUE(state.events.empty());

  PlainRows fast, slow;
  ASSERT_TRUE(hosq::detail::parse_value<FlatReader>(fast, input).is_ok());
  ASSERT_TRUE(hosq::detail::decode_into<FlatReader>(slow, input).is_ok());
  ASSERT_EQ(fast.rows->size(), 2U);
  ASSERT_EQ(fast.rows->size(), slow.rows->size());
  EXPECT_EQ(*fast.version, *slow.version);
  for (std::size_t i = 0; i < fast.rows->size(); ++i) {
    const auto& a = (*fast.rows)[i];
    const auto& b = (*slow.rows)[i];
    EXPECT_EQ(*a.id, *b.id);
    EXPECT_EQ(*a.label, *b.label);
    EXPECT_EQ(*a.values, *b.values);
  }
  EXPECT_EQ(*(*fast.rows)[1].label, "a\tb");
}

TEST(TomlSemantic, FlatPreflightAcceptsOneGroupAndResetsKeysPerRow) {
  FlatReader reader;
  FlatReader::state_type state;
  for (const std::string_view input : {
           "id = 0\nrows = [{id=1}, {id=2},]\ntail = [3,4]",
           "id = 0\n[[rows]]\nid = 1\n[[rows]]\nid = 2",
       }) {
    SCOPED_TRACE(input);
    ASSERT_TRUE(reader.prepare_flat_document(state, input));
    EXPECT_TRUE(state.events.empty());
  }
  for (const std::string_view input : {
           "rows = [{id=1}]\n[[more]]\nid = 2",
           "[[rows]]\nmore = [{id=1}]",
           "rows = [{id=1}]\nmore = [{id=2}]",
           "rows = []\n[[rows]]\nid = 1",
           "rows = [{id=1, id=2}]",
       }) {
    SCOPED_TRACE(input);
    EXPECT_FALSE(reader.prepare_flat_document(state, input));
  }
}

TEST(TomlSemantic, FlatTableArrayFallsBackWithoutChangingErrorPrecedence) {
  constexpr std::array<std::string_view, 6> cases = {
      "version = 'new'\nrows = [{'id' = 7, label = 'inline'}]\n",
      "version = 'new'\n[[rows]]\nid = 2147483648\nid = 5\n",
      "version = 'new'\n[[rows]]\nid = 1\n'oops' = [1, {nested = true}]\n",
      "version = 'new'\n[[rows]]\nid = 1\n[rows.extra]\na = 1\n",
      "version = 'new'\n[[rows]]\nid = 1\n[[other]]\nid = 2\n",
      "version = 'new'\n[[rows]]\nid = [1,2\n"};
  for (const auto input : cases) {
    SCOPED_TRACE(input);
    FlatReader r;
    FlatReader::state_type state;
    EXPECT_FALSE(r.prepare_flat_document(state, input));

    PlainRows fast, slow;
    const auto ef = hosq::detail::parse_value<FlatReader>(fast, input);
    const auto es = hosq::detail::decode_into<FlatReader>(slow, input);
    EXPECT_EQ(ef.code, es.code);
    EXPECT_EQ(ef.offset, es.offset);
    EXPECT_EQ(ef.detail, es.detail);
    EXPECT_EQ(ef.path, es.path);
    EXPECT_EQ(*fast.version, *slow.version);
    EXPECT_EQ(fast.rows->size(), slow.rows->size());
  }
}

TEST(TomlSemantic, InlineRowsKeepExactIndexedTokenSpansAndRollback) {
  constexpr std::string_view input =
      "rows = [\r\n # first row\r\n"
      "{label = 'first', id = +1_000, values = [1, # array spans\r\n"
      "  0x13, -2147483648,]},\r\n"
      "{values = [], label = \"a\\tb\", id = 7},\r\n"
      "]\r\nversion = 'later'";
  FlatReader r;
  FlatReader::state_type flat, indexed;
  ASSERT_TRUE(r.prepare_flat_document(flat, input));
  EXPECT_TRUE(flat.nodes.empty());
  EXPECT_TRUE(flat.events.empty());
  r.reset(indexed, input);
  ASSERT_TRUE(r.error(indexed).is_ok());
  while (true) {
    ASSERT_TRUE(r.next_token(indexed));
    const auto save = flat.checkpoint();
    ASSERT_TRUE(r.next_token(flat));
    const auto actual = r.current_token(flat);
    const auto expected = r.current_token(indexed);
    EXPECT_EQ(actual.offset, expected.offset);
    EXPECT_EQ(actual.type, expected.type);
    EXPECT_EQ(actual.context, expected.context);
    EXPECT_EQ(actual.length, expected.length);
    EXPECT_EQ(flat.scalar, indexed.scalar);
    flat.rollback(save);
    ASSERT_TRUE(r.next_token(flat));
    EXPECT_EQ(flat.token.offset, actual.offset);
    EXPECT_EQ(flat.token.length, actual.length);
    if (actual.type == TokenType::End) break;
  }

  PlainRows a, b;
  ASSERT_TRUE(hosq::detail::parse_value<FlatReader>(a, input).is_ok());
  ASSERT_TRUE(hosq::detail::decode_into<FlatReader>(b, input).is_ok());
  EXPECT_EQ(*a.version, *b.version);
  ASSERT_EQ(a.rows->size(), 2U);
  ASSERT_EQ(b.rows->size(), a.rows->size());
  for (std::size_t i = 0; i < a.rows->size(); ++i) {
    EXPECT_EQ(*(*a.rows)[i].id, *(*b.rows)[i].id);
    EXPECT_EQ(*(*a.rows)[i].label, *(*b.rows)[i].label);
    EXPECT_EQ(*(*a.rows)[i].values, *(*b.rows)[i].values);
  }
}

struct InlineEffectRow {
  static inline std::size_t constructed = 0;
  hosq::Field<"id", types::Int32> id = []()->hosq::Field<"id", types::Int32> {
    ++constructed;
    return hosq::Field<"id", types::Int32>{};
  }
  ();
};

static_assert(CanPrepareToml<FlatDocument<InlineEffectRow>>);

TEST(TomlSemantic, MalformedInlineRowsReportSyntaxAndDocumentRemainsValid) {
  constexpr std::array<std::string_view, 6> bad = {
      "version = 'new'\nrows = [{id=1},{id=2,id=3}]",
      "version = 'new'\nrows = [{id=1},{id=2,}]",
      "version = 'new'\nrows = [{id=1},{id=[1,2}]",
      "version = 'new'\nrows = [{id=1}]\ntrailing=",
      "version = 'new'\nrows = [{id=1}]\nversion='duplicate'",
      "version = 'new'\nrows = [{id=1}]\n#\xff"};
  for (const auto input : bad) {
    SCOPED_TRACE(input);
    FlatReader r;
    FlatReader::state_type s;
    EXPECT_FALSE(r.prepare_flat_document(s, input));
    FlatDocument<InlineEffectRow> a, b;
    *a.version = *b.version = "old";
    InlineEffectRow::constructed = 0;
    const auto actual = hosq::detail::parse_value<FlatReader>(a, input);
    const auto reference = hosq::detail::decode_into<FlatReader>(b, input);
    EXPECT_FALSE(actual.is_ok());
    EXPECT_EQ(actual.code, reference.code);
    EXPECT_EQ(actual.offset, reference.offset);
    EXPECT_EQ(actual.detail, reference.detail);
    EXPECT_EQ(actual.path, reference.path);
    // A failure may update a's output. It must still be a valid C++ object
    // that can be destroyed or reused, not a successful schema value.
    a = {};
  }
  FlatDocument<InlineEffectRow> a;
  InlineEffectRow::constructed = 0;
  ASSERT_TRUE(
      hosq::detail::parse_value<FlatReader>(a, "version='new'\nrows=[{id=1},{id=2}]").is_ok());
  EXPECT_EQ(InlineEffectRow::constructed, 2U);
}

TEST(TomlSemantic, InlineRowsConstructEachValidRowOnce) {
  InlineEffectRow::constructed = 0;
  FlatDocument<InlineEffectRow> good;
  ASSERT_TRUE(
      hosq::detail::parse_value<FlatReader>(good, "version='v1'\nrows=[{id=7},{id=-2},]").is_ok());
  EXPECT_EQ(InlineEffectRow::constructed, 2U);
  ASSERT_EQ(good.rows->size(), 2U);
  EXPECT_EQ(*(*good.rows)[0].id, 7);
  EXPECT_EQ(*(*good.rows)[1].id, -2);
}

TEST(TomlSemantic, InlineRowsReadFullRangeAndRejectOverflow) {
  using Wide = FlatDocument<FlatRow<hosq::Field<"id", types::Int64>>>;
  Wide result;
  ASSERT_TRUE(hosq::detail::parse_value<FlatReader>(result,
                                                    "version='v1'\nrows=[{id=-9223372036854775808},"
                                                    "{id=+9223372036854775807}, {id=0x7f}]")
                  .is_ok());
  ASSERT_EQ(result.rows->size(), 3U);
  EXPECT_EQ(*result.rows->at(0).id, std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(*result.rows->at(1).id, std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(*result.rows->at(2).id, 127);
  for (const std::string_view bad :
       {"rows=[{id=9223372036854775808}]", "rows=[{id=-9223372036854775809}]", "rows=[{id=01}]"}) {
    SCOPED_TRACE(bad);
    Wide destination;
    const auto error = hosq::detail::parse_value<FlatReader>(destination, bad);
    EXPECT_FALSE(error.is_ok());
    FlatReader reader;
    FlatReader::state_type state;
    reader.reset(state, bad);
    EXPECT_EQ(error.code, reader.error(state).code);
    EXPECT_EQ(error.offset, reader.error(state).offset);
  }
}

TEST(TomlSemantic, ColdContinuationEntersQuotedRowsAndDottedTableSuffix) {
  struct Stats {
    hosq::Field<"level", types::Int32> level;
  };

  struct Extra {
    hosq::Field<"tag", cursor_test::Text> tag;
  };

  struct Doc {
    hosq::Field<"version", cursor_test::Text> version;
    decltype(FlatDocument<InlineEffectRow>::rows) rows;
    Entry<Key<"stats">, Elem<scan::object | decode::to<Stats> | store::assign, encode::value>> stats;
    Entry<Key<"extra">, Elem<scan::object | decode::to<Extra> | store::assign, encode::value>> extra;
  };

  for (const std::string_view input :
       {"version='v1'\nrows=[{id=1},{'id'=2}]\nstats.level=7\n[extra]\ntag='x'",
        "version='v1'\nrows=[{id=1},{id=2}]\nstats.level=7\n[extra]\ntag='x'",
        "version='v1'\n[[rows]]\nid=1\n[[rows]]\nid=2\n"
        "[stats]\nlevel=7\n[extra]\ntag='x'"}) {
    SCOPED_TRACE(input);
    InlineEffectRow::constructed = 0;
    Doc candidate;
    const auto actual = hosq::detail::parse_value<FlatReader>(candidate, input);
    ASSERT_TRUE(actual.is_ok()) << actual.detail;
    EXPECT_EQ(InlineEffectRow::constructed, 2U);
    Doc reference;
    ASSERT_TRUE(hosq::detail::decode_into<FlatReader>(reference, input).is_ok());
    EXPECT_EQ(InlineEffectRow::constructed, 4U);
    EXPECT_EQ(*candidate.version, *reference.version);
    ASSERT_EQ(candidate.rows->size(), 2U);
    EXPECT_EQ(*candidate.rows->at(0).id, 1);
    EXPECT_EQ(*candidate.rows->at(1).id, 2);
    EXPECT_EQ(*candidate.stats->level, 7);
    EXPECT_EQ(*candidate.extra->tag, "x");
  }
}

struct StreamObserveOnce {
  static inline std::size_t calls = 0;

  auto operator()(int value) const -> int {
    ++calls;
    return value;
  }
};

TEST(TomlSemantic, ColdInlineContinuationDoesNotRepeatTypedMemberCallbacks) {
  using Id = hosq::Entry<hosq::Key<"id">, Elem<scan::scalar | decode::detail::number<int> |
                                                   step<StreamObserveOnce> | store::assign,
                                               encode::value>>;
  using Row = FlatRow<Id>;
  FlatDocument<Row> doc;
  constexpr std::string_view in =
      "version = 'v1'\nrows=[{id=3, label='normal'},"
      "{id=4, 'label'='tail'}]";
  StreamObserveOnce::calls = 0;
  ASSERT_TRUE(hosq::detail::parse_value<FlatReader>(doc, in).is_ok());
  EXPECT_EQ(StreamObserveOnce::calls, 2U);
  ASSERT_EQ(doc.rows->size(), 2U);
  EXPECT_EQ(*doc.rows->at(0).id, 3);
  EXPECT_EQ(*doc.rows->at(1).id, 4);
  EXPECT_EQ(*doc.rows->at(1).label, "tail");
}

TEST(TomlSemantic, ColdContinuationCanRestoreEarlierCompactCheckpoint) {
  constexpr std::array<std::string_view, 1> root = {"rows"};
  constexpr std::array<std::string_view, 2> row = {"id", "label"};
  constexpr std::string_view in = "rows=[{id=4, 'label'='tail'}]";
  FlatReader reader;
  FlatReader::state_type state;
  ASSERT_TRUE(reader.prepare_flat_inline_stream(state, in, root, row, "rows"));
  while (true) {
    ASSERT_TRUE(reader.next_token(state));
    const auto token = reader.current_token(state);
    ASSERT_NE(token.type, TokenType::End);
    if (token.offset == in.find('4')) break;
  }
  const auto before = state.checkpoint();
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_FALSE(state.flat.active);
  const auto expected = reader.current_token(state);
  state.rollback(before);
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_FALSE(state.flat.active);
  const auto actual = reader.current_token(state);
  EXPECT_EQ(actual.offset, expected.offset);
  EXPECT_EQ(actual.length, expected.length);
  EXPECT_EQ(actual.type, expected.type);
}

TEST(TomlSemantic, OrdinaryApiStreamsOnlyMechanicallyEligibleSchemas) {
  constexpr std::string_view mixed =
      "version = 'v1'\nrows=[{id=1,label='first'},"
      "{id=2,'label'='tail',values=[1_000,0x5,]}]";
  FlatReader reader;
  FlatReader::state_type state;
  ASSERT_TRUE(ext::EntryInput<FlatReader>{}.prepare_document<PlainRows>(reader, state, mixed));
  EXPECT_TRUE(state.flat.single_pass);
  EXPECT_TRUE(state.nodes.empty());
  EXPECT_TRUE(state.events.empty());
  PlainRows actual, reference;
  ASSERT_TRUE(hosq::detail::parse_value<FlatReader>(actual, mixed).is_ok());
  ASSERT_TRUE(hosq::detail::decode_into<FlatReader>(reference, mixed).is_ok());
  ASSERT_EQ(actual.rows->size(), 2U);
  EXPECT_EQ(*actual.rows->at(0).id, 1);
  EXPECT_EQ(*actual.rows->at(1).label, "tail");
  EXPECT_EQ(*actual.rows->at(1).values, *reference.rows->at(1).values);

  constexpr std::string_view aot = "version='v1'\n[[rows]]\nid=3";
  ASSERT_TRUE(ext::EntryInput<FlatReader>{}.prepare_document<PlainRows>(reader, state, aot));
  EXPECT_FALSE(state.flat.single_pass);
  EXPECT_TRUE(state.events.empty());
}

TEST(TomlSemantic, OrdinaryStreamKeyWitnessRejectsChangedSpanAndHandlerOrder) {
  constexpr auto input = std::string_view{"rows=[{label = 'first', id = 7, values = [2]}]"};
  FlatReader reader;
  FlatReader::state_type state;
  ASSERT_TRUE(ext::EntryInput<FlatReader>{}.prepare_document<PlainRows>(reader, state, input));
  for (;;) {
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_NE(state.token.type, TokenType::End);
    if (state.token.offset == input.find("label")) break;
  }
  const auto checkpoint = state.checkpoint();

  int selected = 0;
  auto id = meta::make_handler<"id">([&]() -> auto { selected = 1; });
  auto label = meta::make_handler<"label">([&]() -> auto { selected = 2; });
  auto values = meta::make_handler<"values">([&]() -> auto { selected = 3; });
  auto exact = std::tuple{id, label, values};
  auto permuted = std::tuple{id, values, label};
  const auto unused = []() -> auto {};
  ASSERT_TRUE(reader.match_const_key(state, exact, unused, std::false_type{}));
  EXPECT_EQ(selected, 2);
  selected = 0;
  ASSERT_TRUE(reader.match_const_key(state, permuted, unused, std::false_type{}));
  EXPECT_EQ(selected, 2);

  state.token.length = 2;  // Same logical cursor, edited published token.
  EXPECT_FALSE(reader.match_const_key(state, exact, unused, std::false_type{}));
  ASSERT_TRUE(reader.next_token(state));
  state.rollback(checkpoint);
  selected = 0;
  EXPECT_TRUE(reader.match_const_key(state, exact, unused, std::false_type{}));
  EXPECT_EQ(selected, 2);
}

TEST(TomlSemantic, OrdinaryStreamKeyLookupKeepsExactIdentityAndDuplicates) {
  using Row = FlatRow<hosq::Field<"id", types::Int32>>;
  for (const std::string_view input :
       {"rows=[{values=[9,4],label='ok',id=17}]\nversion='v1'", "rows=[{label='one','label'='two'}]",
        "rows=[{id=3,unknown=1}]", "rows=[{id=3,id=4}]", "rows=[{id=3}]\nrows=[]",
        "version='foo'\nrows=[{id=1}]\n[version]\nextra=0"}) {
    SCOPED_TRACE(input);
    FlatDocument<Row> actual, reference;
    const auto first = hosq::detail::parse_value<FlatReader>(actual, input);
    const auto second = hosq::detail::decode_into<FlatReader>(reference, input);
    ASSERT_EQ(first.code, second.code);
    EXPECT_EQ(first.offset, second.offset);
    EXPECT_EQ(first.detail, second.detail);
    EXPECT_EQ(first.path, second.path);
    if (first.is_ok()) {
      EXPECT_EQ(*actual.version, *reference.version);
      ASSERT_EQ(actual.rows->size(), 1U);
      ASSERT_EQ(reference.rows->size(), 1U);
      EXPECT_EQ(*actual.rows->front().id, *reference.rows->front().id);
      EXPECT_EQ(*actual.rows->front().label, *reference.rows->front().label);
      EXPECT_EQ(*actual.rows->front().values, *reference.rows->front().values);
    }
  }
}

TEST(TomlSemantic, OrdinaryInlineIntegerArrayKeepsColdSyntaxAndSpeculation) {
  constexpr std::string_view input =
      "version='v1'\nrows=[{id=1,values=[0, 0x10, # a comment\r\n"
      " +1_000, -2147483648, 2147483647,]}]";
  FlatReader reader;
  FlatReader::state_type state;
  ASSERT_TRUE(ext::EntryInput<FlatReader>{}.prepare_document<PlainRows>(reader, state, input));
  ASSERT_TRUE(state.flat.single_pass);
  while (true) {
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_NE(state.token.type, TokenType::End);
    if (state.token.type == TokenType::ArrayBegin && input[state.token.offset + 1] == '0') break;
  }
  const auto saved = state.checkpoint();
  std::vector<std::uint32_t> rejected{2};
  EXPECT_FALSE(reader.try_read_flat_array(state, rejected));
  EXPECT_EQ(rejected, (std::vector<std::uint32_t>{2}));
  EXPECT_EQ(state.pos, saved.pos);
  EXPECT_EQ(state.token.offset, saved.token.offset);
  std::vector<std::int32_t> values;
  ASSERT_TRUE(reader.try_read_flat_array(state, values));
  EXPECT_EQ(values, (std::vector<std::int32_t>{0, 16, 1000, std::numeric_limits<std::int32_t>::min(),
                                               std::numeric_limits<std::int32_t>::max()}));
  EXPECT_EQ(state.token.type, TokenType::ArrayEnd);
  state.rollback(saved);
  std::vector<std::int32_t> replay;
  ASSERT_TRUE(reader.try_read_flat_array(state, replay));
  EXPECT_EQ(replay, values);
}

TEST(TomlSemantic, OrdinaryTypedIntegerArrayHandlesFull32BitWidth) {
  constexpr std::string_view valid =
      "rows=[{id=0,values=[-2147483648, +2147483647, 1_000_000_000, 0x10, 0]}]";
  PlainRows actual, reference;
  EXPECT_TRUE(hosq::detail::parse_value<FlatReader>(actual, valid).is_ok());
  EXPECT_TRUE(hosq::detail::decode_into<FlatReader>(reference, valid).is_ok());
  ASSERT_EQ(actual.rows->size(), 1U);
  ASSERT_EQ(reference.rows->size(), 1U);
  EXPECT_EQ(*actual.rows->front().values, *reference.rows->front().values);
  for (const std::string_view invalid :
       {"rows=[{values=[2147483648]}]", "rows=[{values=[-2147483649]}]",
        "rows=[{values=[0123456789]}]", "rows=[{values=[+10000000000]}]",
        "rows=[{values=[2147483648]},{id=1,}]"}) {
    SCOPED_TRACE(invalid);
    PlainRows fast, indexed;
    const auto first = hosq::detail::parse_value<FlatReader>(fast, invalid);
    const auto second = hosq::detail::decode_into<FlatReader>(indexed, invalid);
    EXPECT_FALSE(first.is_ok());
    EXPECT_EQ(first.code, second.code);
    EXPECT_EQ(first.offset, second.offset);
    EXPECT_EQ(first.detail, second.detail);
    EXPECT_EQ(first.path, second.path);
  }
}

TEST(TomlSemantic, OrdinaryStreamKeepsNativeFailurePrecedence) {
  using WithEffects = FlatDocument<InlineEffectRow>;
  for (const std::string_view input :
       {"version='new'\nrows=[{id=2147483648},{id=2,}]",
        "version='new'\nrows=[{id=2147483648}]\nroot=", "version='new'\nrows=[{id=2147483648}]",
        "[[parent.arr]]\n[[parent.arr]]\n[parent]\nnot_arr=1"}) {
    SCOPED_TRACE(input);
    WithEffects actual, reference;
    const auto first = hosq::detail::parse_value<FlatReader>(actual, input);
    const auto second = hosq::detail::decode_into<FlatReader>(reference, input);
    ASSERT_FALSE(first.is_ok());
    EXPECT_EQ(first.code, second.code);
    EXPECT_EQ(first.offset, second.offset);
    EXPECT_EQ(first.detail, second.detail);
    EXPECT_EQ(first.path, second.path);
    actual = {};
  }
}

TEST(TomlSemantic, FlatTableArraySemanticFailureRetainsExactDiagnostics) {
  constexpr std::array<std::string_view, 10> cases = {
      "version = 'new'\nrows=[{id=1},{id=2147483648}]",
      "version = 'new'\nrows=[{values=[1,2,2147483648]}]",
      "version = 'new'\nrows=[{values=[1,2.0]}]",
      "version = 'new'\nrows=[{label=3}]",
      "version = 'new'\nrows=[{unknown=3}]",
      "version = 'new'\n[[rows]]\nid = 2147483648\n",
      "version = 'new'\n[[rows]]\nvalues = [1,2,2147483648]\n",
      "version = 'new'\n[[rows]]\nvalues = [1,2.0]\n",
      "version = 'new'\n[[rows]]\nlabel = 3\n",
      "version = 'new'\n[[rows]]\nunknown = 3\n",
  };
  for (const auto input : cases) {
    SCOPED_TRACE(input);
    FlatReader r;
    FlatReader::state_type state;
    ASSERT_TRUE(ext::EntryInput<FlatReader>{}.prepare_document<PlainRows>(r, state, input));

    PlainRows fast, slow;
    *fast.version = *slow.version = "old";
    const auto ef = hosq::detail::parse_value<FlatReader>(fast, input);
    const auto es = hosq::detail::decode_into<FlatReader>(slow, input);
    EXPECT_FALSE(ef.is_ok());
    EXPECT_EQ(ef.code, es.code);
    EXPECT_EQ(ef.offset, es.offset);
    EXPECT_EQ(ef.detail, es.detail);
    EXPECT_EQ(ef.path, es.path);
    EXPECT_EQ(*fast.version, *slow.version);
    EXPECT_EQ(fast.rows->size(), slow.rows->size());
  }
}

TEST(TomlSemantic, IntegralArrayWriterPreservesSeparatorsAndLimits) {
  struct Document {
    hosq::Field<"values", cursor_test::List<types::Int64>> values;
  } source;

  *source.values = std::vector<std::int64_t>{-33, std::numeric_limits<std::int64_t>::min(), 0};

  std::string out;
  ASSERT_FALSE(hosq::dump<toml::Writer<>>(source, out));
  EXPECT_EQ(out, "\"values\" = [-33, -9223372036854775808, 0]\n");

  std::string partial;
  const auto limited_error = (hosq::dump<toml::Writer<64, 17>>(source, partial));
  EXPECT_TRUE(limited_error);
  EXPECT_EQ(limited_error.code, ErrorCode::output_too_large);
  EXPECT_EQ(partial, "\"values\" = [-33, ");
}

TEST(TomlSemantic, SignedArrayWriterKeepsBytesAcrossStagingBoundaries) {
  struct Document {
    hosq::Field<"values", cursor_test::List<types::Int64>> values;
    hosq::Field<"date", types::LocalDate> date;
  } source;

  const std::vector<std::int64_t> edges{std::numeric_limits<std::int64_t>::min(),
                                        -10001,
                                        -10000,
                                        -9999,
                                        -1000,
                                        -100,
                                        -10,
                                        -9,
                                        0,
                                        9,
                                        10,
                                        99,
                                        100,
                                        999,
                                        1000,
                                        9999,
                                        10000,
                                        10001,
                                        std::numeric_limits<std::int64_t>::max()};
  std::vector<std::int64_t> values;
  for (int i = 0; i < 13; ++i) values.insert(values.end(), edges.begin(), edges.end());
  *source.values = values;
  *source.date = LocalDateValue{.year = 2000, .month = 2, .day = 29};
  std::string expected = "\"values\" = [";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) expected += ", ";
    expected += std::to_string(values[i]);
  }
  expected += "]\n\"date\" = 2000-02-29\n";

  std::string out;
  ASSERT_FALSE(hosq::dump<toml::Writer<>>(source, out));
  EXPECT_EQ(out, expected);

  // A bounded writer deliberately continues to use the per-element fallback.
  std::string bounded;
  ASSERT_FALSE((hosq::dump<toml::Writer<64, 4096>>(source, bounded)));
  EXPECT_EQ(bounded, out);
  Document decoded;
  ASSERT_TRUE(hosq::detail::parse_value<toml::Reader<>>(decoded, out).is_ok());
  EXPECT_EQ(*decoded.values, *source.values);
  EXPECT_EQ(*decoded.date, *source.date);
}

TEST(TomlSemantic, TemporalArraysAndInlineTablesKeepWriterStructure) {
  using Nested = Elem<scan::object | decode::to<TemporalDocument<types::LocalTime>> | store::assign,
                      encode::value>;

  struct Document {
    Entry<Key<"dates">, cursor_test::List<types::LocalDate>> dates;
    Entry<Key<"nested">, Nested> nested;
  } document;

  ASSERT_TRUE(hosq::detail::parse_value<toml::Reader<>>(document,
                                                        "dates = [2000-01-01, 2001-01-01]\n"
                                                        "nested = { value = 12:34:56.5 }\n")
                  .is_ok());
  std::string output;
  const auto writer_error = hosq::dump<toml::Writer<>>(document, output);
  ASSERT_FALSE(writer_error) << writer_error.detail;
  EXPECT_EQ(output,
            "\"dates\" = [2000-01-01, 2001-01-01]\n"
            "\"nested\" = {\"value\" = 12:34:56.5}\n");
}

TEST(TomlSemantic, LegacyTraversalKeepsArbitraryDatetimeFractions) {
  toml::Reader reader;
  toml::Reader<>::state_type state;
  const std::string input = "value = 00:00:00.123456789123456789\n";
  reader.reset(state, input);
  ASSERT_TRUE(reader.error(state).is_ok());
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.next_token(state));
  const auto token = reader.current_token(state);
  EXPECT_EQ(input.substr(token.offset, token.length), "00:00:00.123456789123456789");
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_EQ(reader.current_token(state).type, TokenType::ObjectEnd);
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_EQ(reader.current_token(state).type, TokenType::End);
}

TEST(TomlSemantic, ForgedTemporalTokenSpansFailWithoutThrowing) {
  toml::Reader reader;
  toml::Reader<>::state_type state;
  LocalDateValue date;
  const std::string input = "value = 2000-01-01";
  for (unsigned attempt = 0; attempt < 3; ++attempt) {
    reader.reset(state, input);
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.next_token(state));
    if (attempt == 0)
      state.token.offset = input.size() + 1;
    else if (attempt == 1)
      state.token.length = input.size();
    else
      state.current = state.nodes.size();
    EXPECT_NO_THROW(EXPECT_FALSE(reader.read_semantic(state, date)));
    EXPECT_EQ(reader.error(state).code, ErrorCode::invalid_state);
  }
}

TEST(TomlSemantic, WideTablePreservesOrderAndRejectsDuplicates) {
  std::string input;
  for (int i = 0; i < 512; ++i) {
    input += "k" + std::to_string(i) + " = " + std::to_string(i) + "\n";
  }
  types::Mapping<cursor_test::Text, types::Int64> doc;
  const auto err = hosq::detail::parse_value<toml::Reader<>>(doc, input);
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(doc.value().size(), 512U);
  EXPECT_EQ(doc.value().entries().front().first, "k0");
  EXPECT_EQ(doc.value().entries().front().second, 0);
  EXPECT_EQ(doc.value().entries().back().first, "k511");
  EXPECT_EQ(doc.value().entries().back().second, 511);

  const std::string dup_input = input + "k0 = 999\n";
  types::Mapping<cursor_test::Text, types::Int64> dup;
  const auto dup_err = hosq::detail::parse_value<toml::Reader<>>(dup, dup_input);
  EXPECT_EQ(dup_err.code, ErrorCode::duplicate_member);
}

TEST(TomlSemantic, PreservesOriginalSourceAndRestoresTokenClassification) {
  const std::array<std::pair<std::string, std::string>, 9> examples{{
      {"\"simpleあ\"", "simpleあ"},
      {"'literal\\n'", "literal\\n"},
      {R"("a\nb")", "a\nb"},
      {"\"\"\"\r\nalpha\r\nbeta\"\"\"", "alpha\nbeta"},
      {R"("""one""""")", "one\"\""},
      {"'''\n\r\nb'''", "\nb"},
      {"\"\"\"a\\\r\n  b\"\"\"", "ab"},
      {"\"\"", ""},
      {R"("\u65e5")", "日"},
  }};
  for (const bool flat : {false, true}) {
    for (const auto& [quoted, decoded] : examples) {
      SCOPED_TRACE(quoted);
      const std::string in = "[[rows]]\nlabel = " + quoted + "\n";
      toml::Reader<> reader;
      toml::Reader<>::state_type state;
      if (flat) {
        ASSERT_TRUE(reader.prepare_flat_document(state, in));
      } else {
        reader.reset(state, in);
        ASSERT_TRUE(reader.error(state).is_ok());
      }
      const auto start = in.find(quoted);
      while (true) {
        ASSERT_TRUE(reader.next_token(state));
        ASSERT_NE(state.token.type, TokenType::End);
        if (state.token.type == TokenType::Scalar && state.token.offset > start) break;
      }
      const auto before = state.checkpoint();
      for (unsigned i = 0; i < 3; ++i) {
        std::string_view source{};
        std::string value;
        ASSERT_TRUE(reader.read_string_source(state, source));
        EXPECT_EQ(source, quoted);
        ASSERT_TRUE(reader.read_string(state, value));
        EXPECT_EQ(value, decoded);
        EXPECT_EQ(state.pos, before.pos);
        if (i == 1) {
          ASSERT_TRUE(reader.next_token(state));
          state.rollback(before);
        }
      }
    }
  }
}

TEST(TomlSemantic, QuotedKeysRetainSpellingWithoutDecodingTwice) {
  const std::string in = "\"a\\u0062\" = 'x'\n";
  toml::Reader<> reader;
  toml::Reader<>::state_type state;
  reader.reset(state, in);
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.next_token(state));
  std::string key;
  std::string_view source{};
  ASSERT_TRUE(reader.read_string(state, key));
  EXPECT_EQ(key, "ab");
  ASSERT_TRUE(reader.read_string_source(state, source));
  EXPECT_EQ(source, "\"a\\u0062\"");
}

TEST(TomlSemantic, CanonicalStringSpanIsNotOverriddenByPublishedToken) {
  for (const bool flat : {false, true}) {
    const std::string input = "[[rows]]\nlabel = \"text\"\n";
    toml::Reader<> reader;
    toml::Reader<>::state_type state;
    if (flat) {
      ASSERT_TRUE(reader.prepare_flat_document(state, input));
    } else {
      reader.reset(state, input);
      ASSERT_TRUE(reader.error(state).is_ok());
    }
    while (true) {
      ASSERT_TRUE(reader.next_token(state));
      ASSERT_NE(state.token.type, TokenType::End);
      if (state.token.offset == input.find("text")) break;
    }
    state.token.offset = state.token.length = std::numeric_limits<std::size_t>::max();
    std::string value;
    std::string_view raw{};
    ASSERT_TRUE(reader.read_string(state, value));
    ASSERT_TRUE(reader.read_string_source(state, raw));
    EXPECT_EQ(value, "text");
    EXPECT_EQ(raw, "\"text\"");
  }
}

TEST(TomlSemantic, RequiredTypedRecordsPreserveIndexedResultsAndDiagnostics) {
  struct Row {
    hosq::Field<"id", types::Int64> id;
    hosq::Field<"name", cursor_test::Text> name;
  };

  using Value = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;

  struct Document {
    hosq::Field<"rows", cursor_test::List<Value>> rows;
  };

  static_assert(ext::toml_flat_schema<Document>());
  for (const std::string text : {
           R"(rows=[{id=7,name="a\"b\\c\u03b1"}, {id=8,name="next"}])",
           R"(rows=[{id=7,name="a\"})",
           R"(rows=[{id=7,name="\uD800"}])",
           R"(rows=[{id=7,name="ok",name="dupe"}])",
           R"(rows=[{id=7,name='''literal
line'''}])",
           R"("rows" = [{'id' = -4, "name" = "abc"}])",
           "rows=[{id=-4,name='α'}]",
           R"(rows=[{id=-4,name="escaped\n"}, {id=5,name="more"}])",
           "[[rows]]\nid=-4\nname='ascii'\n",
           R"(rows=[{id=-4, name="foo", bad=4}])",
           R"(rows=[{id=-4, name="foo", name='dup'}])",
           R"(rows=[{id=0},{id=-4,name="foo"}])",
           R"(rows=[{name="foo", id=-4}])",
           "rows=[{id=-4, name='ascii'}]\n#\xff",
           "rows=[{id=-4, name='\xff'}]",
           "rows=[{id='wrong', name='late'}]\ntail..=1",
       }) {
    SCOPED_TRACE(text);
    Document streaming, indexed;
    const auto fast = hosq::detail::parse_value<toml::Reader<>>(streaming, text);
    hosq::detail::Decoder<toml::Reader<>> oracle;
    const auto normal = oracle.decode(indexed, text);
    EXPECT_EQ(fast.code, normal.code);
    EXPECT_EQ(fast.offset, normal.offset);
    EXPECT_EQ(fast.detail, normal.detail);
    EXPECT_EQ(fast.path, normal.path);
    if (!normal && !fast) {
      ASSERT_EQ(streaming.rows->size(), indexed.rows->size());
      for (std::size_t k = 0; k < streaming.rows->size(); ++k) {
        EXPECT_EQ(*(*streaming.rows)[k].id, *(*indexed.rows)[k].id);
        EXPECT_EQ(*(*streaming.rows)[k].name, *(*indexed.rows)[k].name);
      }
    }
  }
}

TEST(TomlSemantic, TypedRowsDoNotReconstructThePrefixDuringColdContinuation) {
  using E = Elem<scan::object | decode::to<InlineEffectRow> | store::assign, encode::value>;

  struct Document {
    hosq::Field<"rows", cursor_test::List<E>> rows;
  };

  const std::string text = R"("rows" = [{"id"=1},{"i\u0064"=2},{id=3}])";
  for (const auto prior : {-1, 0, 2}) {
    auto make_document = [&]() -> auto {
      Document d;
      if (prior >= 0) {
        auto& rows = *d.rows;
        for (int k = 0; k < prior; ++k) *rows.emplace_back().id = 900 + k;
      }
      return d;
    };
    auto fast = make_document(), indexed = make_document();
    InlineEffectRow::constructed = 0;
    const auto actual = hosq::detail::parse_value<toml::Reader<>>(fast, text);
    const auto actual_count = InlineEffectRow::constructed;
    InlineEffectRow::constructed = 0;
    hosq::detail::Decoder<toml::Reader<>> reader;
    const auto reference = reader.decode(indexed, text);
    EXPECT_EQ(actual.code, reference.code);
    EXPECT_EQ(actual.offset, reference.offset);
    EXPECT_EQ(actual.path, reference.path);
    EXPECT_EQ(actual_count, InlineEffectRow::constructed);
    if (prior < 0) {
      ASSERT_FALSE(actual);
      EXPECT_GT(actual_count,
                0U);  // Compare to the native construction count above.
    }
    if (!actual && !reference) {
      ASSERT_EQ(fast.rows->size(), indexed.rows->size());
      for (std::size_t i = 0; i < fast.rows->size(); ++i)
        EXPECT_EQ(*(*fast.rows)[i].id, *(*indexed.rows)[i].id);
    }
  }
}

TEST(TomlSemantic, StreamQuotedKeySourceMatchesOriginalSpelling) {
  toml::Reader<> reader;
  toml::Reader<>::state_type state;

  struct Row {
    hosq::Field<"id", types::Int64> id;
  };

  using E = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;

  struct Document {
    hosq::Field<"rows", cursor_test::List<E>> rows;
  };

  ASSERT_TRUE(ext::EntryInput<toml::Reader<>>{}.prepare_document<Document>(
      reader, state, R"("rows" = [{'id' = 1}])"));
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.next_token(state));
  const auto checkpoint = state.checkpoint();
  for (int i = 0; i < 2; ++i) {
    std::string value;
    std::string_view source;
    ASSERT_TRUE(reader.read_string(state, value));
    ASSERT_TRUE(reader.read_string_source(state, source));
    EXPECT_EQ(value, "rows");
    EXPECT_EQ(source, R"("rows")");
    ASSERT_TRUE(reader.next_token(state));
    state.rollback(checkpoint);
  }
}

TEST(TomlSemantic, StreamedRealArraysPreserveNumericCategoryAndBinary64Bits) {
  struct Row {
    hosq::Field<"samples", cursor_test::List<types::Float64>> samples;
  };

  using E = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;

  struct Document {
    hosq::Field<"rows", cursor_test::List<E>> rows;
  };

  static_assert(ext::toml_flat_schema<Document>());
  for (const std::string_view payload : {
           "",
           "-0.0, +0.0, 1e0, -1E-2",
           "1_000.00_1, +inf, -nan",
           "4.9406564584124654e-324, 1.7976931348623157e308",
           "-0.0, # UTF-8: 星\n 2.0,",
           "01.0",
           "1.e2",
           ".5",
           "1e",
           "1e999",
           "0.0, 2",
           "0.0, true, 1.0",
           "1.0__0",
           "1e-1000",
       }) {
    SCOPED_TRACE(payload);
    const std::string wire = R"("rows" = [{"samples" = [)" + std::string(payload) + "]}]";
    Document fast, reference;
    const auto got = hosq::detail::parse_value<toml::Reader<>>(fast, wire);
    hosq::detail::Decoder<toml::Reader<>> decoder;
    const auto want = decoder.decode(reference, wire);
    ASSERT_EQ(got.code, want.code);
    EXPECT_EQ(got.detail, want.detail);
    EXPECT_EQ(got.offset, want.offset);
    EXPECT_EQ(got.path, want.path);
    if (got) continue;
    const auto& actual = (*fast.rows->at(0).samples);
    const auto& expected = (*reference.rows->at(0).samples);
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(actual[i]), std::bit_cast<std::uint64_t>(expected[i]));
    }
  }
}

}  // namespace
