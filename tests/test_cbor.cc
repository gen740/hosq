#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hosq/detail/byte_data.hh"
#include "hosq/format/cbor/reader.hh"
#include "hosq/format/cbor/writer.hh"
#include "hosq/format/msgpack/reader.hh"
#include "hosq/format/msgpack/writer.hh"
#include "hosq/hosq.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;

struct CborPayload {
  hosq::Field<"name", cursor_test::Text> name;
  hosq::Field<"neg", types::Int64> neg;
  hosq::Field<"big", types::Uint64> big;
  hosq::Field<"ratio", types::Float64> ratio;
  hosq::Field<"ok", types::Bool> ok;
  hosq::Field<"none", types::Null> none;
  hosq::Field<"values", cursor_test::List<types::Int64>> values;
};

struct CborRecord {
  hosq::Field<"id", types::Uint64> id;
  hosq::Entry<hosq::Key<"payload">,
              Elem<scan::object | decode::to<CborPayload> | store::assign, encode::value>>
      payload;
};

TEST(CborReader, Binary16WideningMatchesTheReferenceForEveryBitPattern) {
  for (std::uint32_t bits = 0; bits <= 0xffff; ++bits) {
    const auto exponent = (bits >> 10) & 31;
    const auto fraction = bits & 1023;
    double expected = 0;
    if (exponent == 0) {
      expected = std::ldexp(static_cast<double>(fraction), -24);
    } else if (exponent < 31) {
      expected = std::ldexp(static_cast<double>(1024 + fraction), static_cast<int>(exponent) - 25);
    } else {
      expected = fraction ? std::numeric_limits<double>::quiet_NaN()
                          : std::numeric_limits<double>::infinity();
    }
    if (bits & 0x8000) expected = -expected;
    const auto narrowed = hosq::detail::exact_float_bits<std::uint16_t>(expected);
    if (std::isnan(expected)) {
      ASSERT_FALSE(narrowed);
    } else {
      ASSERT_EQ(narrowed, bits);
    }
    const auto actual = cbor::detail::decode_half(static_cast<std::uint16_t>(bits));
    ASSERT_EQ(std::bit_cast<std::uint64_t>(actual), std::bit_cast<std::uint64_t>(expected)) << bits;
  }
}

TEST(CborReader, SignedAlternativeCanReuseInputAfterUnsignedDeclines) {
  // Major type 1 encodes -1 - n, including INT64_MIN.
  const std::array<unsigned char, 9> wire{0x3b, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
  for (std::size_t size = 0; size <= wire.size(); ++size) {
    const unsigned char* cursor = wire.data();
    const auto* end = cursor + size;
    std::uint64_t u = 17;
    EXPECT_FALSE(cbor::detail::read_int_local(cursor, end, u));
    EXPECT_EQ(cursor, wire.data());
    EXPECT_EQ(u, 17u);
    std::int64_t v = 23;
    if (size < wire.size()) {
      EXPECT_FALSE(cbor::detail::read_int_local(cursor, end, v));
      EXPECT_EQ(cursor, wire.data());
      EXPECT_EQ(v, 23);
    } else {
      ASSERT_TRUE(cbor::detail::read_int_local(cursor, end, v));
      EXPECT_EQ(cursor, end);
      EXPECT_EQ(v, std::numeric_limits<std::int64_t>::min());
    }
  }
}

TEST(CborWriter, CountsOnlyCompletedMapPairsIncludingNestedValues) {
  for (unsigned pairs : {0u, 1u, 23u, 24u, 255u, 256u}) {
    std::string out;
    cbor::Writer<> writer(out);
    (void)writer.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
    for (unsigned i = 0; i < pairs; ++i) {
      ASSERT_TRUE(writer.write_number(i));
      (void)writer.write({.length = 0, .type = TokenType::ArrayBegin, .context = 0});
      ASSERT_TRUE(writer.write_boolean(true));
      (void)writer.write({.length = 0, .type = TokenType::ArrayEnd, .context = 0});
    }
    (void)writer.write({.length = 0, .type = TokenType::ObjectEnd, .context = 0});
    (void)writer.write({.length = 0, .type = TokenType::End, .context = 0});
    ASSERT_TRUE(writer.error().is_ok());
    ASSERT_FALSE(out.empty());
    EXPECT_EQ(static_cast<unsigned char>(out[0]), pairs <= 23    ? 0xa0 + pairs
                                                  : pairs <= 255 ? 0xb8
                                                                 : 0xb9);
    if (pairs >= 24 && pairs <= 255) EXPECT_EQ(static_cast<unsigned char>(out[1]), pairs);
    if (pairs == 256) {
      EXPECT_EQ(static_cast<unsigned char>(out[1]), 1u);
      EXPECT_EQ(static_cast<unsigned char>(out[2]), 0u);
    }
  }
  std::string partial;
  cbor::Writer<> writer(partial);
  (void)writer.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
  ASSERT_TRUE(writer.write_number(7));
  (void)writer.write({.length = 0, .type = TokenType::ObjectEnd, .context = 0});
  EXPECT_EQ(writer.error().code, ErrorCode::invalid_state);
  EXPECT_EQ(partial, std::string("\xa0\x07", 2));
}

TEST(CborWriter, RoundTripsRecordsLargeArraysAndBoundaries) {
  cursor_test::List<Elem<scan::object | decode::to<CborRecord> | store::assign, encode::value>> src;
  for (std::size_t i = 0; i < 30; ++i) {
    CborRecord r;
    *r.id = i * 1000;
    *r.payload->name = "item_" + std::to_string(i);
    *r.payload->neg = -static_cast<std::int64_t>(i * 100 + 1);
    *r.payload->big = std::uint64_t{1} << 62;
    *r.payload->ratio = static_cast<double>(i) * 0.25;
    *r.payload->ok = (i % 2) == 0;
    *r.payload->none = nullptr;
    *r.payload->values =
        std::vector<std::int64_t>{std::numeric_limits<std::int64_t>::min(), -25, -24, -1, 0, 23, 24,
                                  std::numeric_limits<std::int64_t>::max()};
    src.value().push_back(std::move(r));
  }

  std::string out;
  ASSERT_FALSE(hosq::dump<cbor::Writer<>>(src, out));

  cursor_test::List<Elem<scan::object | decode::to<CborRecord> | store::assign, encode::value>> dst;
  const auto err = hosq::detail::parse_value<cbor::Reader<>>(dst, out);
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(dst.value().size(), 30U);
  EXPECT_EQ(*dst.value()[0].id, 0U);
  EXPECT_EQ(*dst.value()[29].id, 29000U);
  EXPECT_EQ(*dst.value()[29].payload->name, "item_29");
  EXPECT_EQ(*dst.value()[29].payload->neg, -2901);
  EXPECT_EQ(*dst.value()[29].payload->big, std::uint64_t{1} << 62);
  EXPECT_EQ(dst.value()[0].payload->values->front(), std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(dst.value()[0].payload->values->back(), std::numeric_limits<std::int64_t>::max());
}

TEST(CborWriter, IntegerHeadAcrossStagingAndOutputLimits) {
  // The final 9-byte head starts at 4093 and cannot fit in the staging buffer.
  std::vector<std::uint64_t> values(4091);
  values.back() = std::numeric_limits<std::uint64_t>::max();
  std::string prefix{"\x99\x0f\xfb", 3};
  prefix.append(4090, '\0');
  const auto expected = prefix + '\x1b' + std::string(8, '\xff');

  std::string out;
  cbor::Writer writer(out);
  ASSERT_TRUE(writer.write_number_array(std::span<const std::uint64_t>(values)));
  EXPECT_EQ(out, expected);

  std::string partial;
  cbor::Writer<64, 4096> limited(partial);
  EXPECT_FALSE(limited.write_number_array(std::span<const std::uint64_t>(values)));
  EXPECT_EQ(limited.error().code, ErrorCode::output_too_large);
  EXPECT_EQ(partial, prefix);
}

TEST(CborWriter, BatchedIntegralEncodingMatchesScalarAcrossBufferFlushes) {
  constexpr std::array<std::int64_t, 17> widths = {std::numeric_limits<std::int64_t>::min(),
                                                   -4294967297,
                                                   -65537,
                                                   -257,
                                                   -25,
                                                   -24,
                                                   -1,
                                                   0,
                                                   23,
                                                   24,
                                                   255,
                                                   256,
                                                   65535,
                                                   65536,
                                                   4294967295,
                                                   4294967296,
                                                   std::numeric_limits<std::int64_t>::max()};
  std::vector<std::int64_t> values;
  for (int i = 0; i < 128; ++i) {
    for (auto value : widths) values.push_back(value);
  }

  std::string batch;
  cbor::Writer<> batched_writer(batch);
  ASSERT_TRUE(batched_writer.write_number_array(std::span<const std::int64_t>(values)));

  std::string scalar;
  cbor::Writer<> scalar_writer(scalar);
  ASSERT_TRUE(scalar_writer.write({0, TokenType::ArrayBegin, 0}).empty());
  for (auto value : values) ASSERT_TRUE(scalar_writer.write_number(value));
  ASSERT_TRUE(scalar_writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(scalar_writer.write({0, TokenType::End, 0}).empty());
  ASSERT_GT(batch.size(), 2 * 4096u);
  EXPECT_EQ(batch, scalar);
}

TEST(CborWriter, ShortStringsMatchAcrossStagingAndOutputLimits) {
  const auto text = std::string(22, 'x') + '\0';
  const auto suffix = '\x77' + text;
  std::string out;
  cbor::Writer writer(out);
  ASSERT_TRUE(writer.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(writer.write_string(""));
  ASSERT_TRUE(writer.write_string(text));
  ASSERT_TRUE(writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(writer.write({0, TokenType::End, 0}).empty());
  EXPECT_EQ(out, std::string("\x82\x60", 2) + suffix);

  const std::string binary(4091, 'x');
  const BytesView payload{::hosq::detail::byte_data(binary.data()), binary.size()};
  std::string crossing;
  cbor::Writer crossing_writer(crossing);
  ASSERT_TRUE(crossing_writer.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(crossing_writer.write_binary(payload));
  ASSERT_TRUE(crossing_writer.write_string(text));
  ASSERT_TRUE(crossing_writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(crossing_writer.write({0, TokenType::End, 0}).empty());
  EXPECT_EQ(crossing, std::string("\x82\x59\x0f\xfb", 4) + binary + suffix);

  std::string partial;
  cbor::Writer<64, 4096> limited(partial);
  ASSERT_TRUE(limited.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(limited.write_binary(payload));
  EXPECT_FALSE(limited.write_string(text));
  EXPECT_EQ(limited.error().code, ErrorCode::output_too_large);
  EXPECT_EQ(partial, std::string("\x80\x59\x0f\xfb", 4) + binary);

  std::string alias;
  cbor::Writer alias_writer(alias);
  ASSERT_TRUE(alias_writer.write_string("shared"));
  std::string_view aliased_payload(alias.data() + 1, alias.size() - 1);
  cbor::Writer alias_array_writer(alias);
  ASSERT_TRUE(alias_array_writer.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(alias_array_writer.write_string(aliased_payload));
  ASSERT_TRUE(alias_array_writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(alias_array_writer.write({0, TokenType::End, 0}).empty());
  EXPECT_EQ(alias, std::string{"\x66shared\x81\x66shared"});
}

TEST(CborReader, DecodesFloat16TagsAndIndefiniteContainers) {
  // Indefinite map: { "h": 1.5 (float16 0x3e00), "t": tag(1) 42, "arr": [_ 1, 2]
  // }
  std::string raw;
  raw.push_back(static_cast<char>(0xbf));  // indefinite map
  raw.push_back(static_cast<char>(0x61));
  raw.push_back('h');
  raw.push_back(static_cast<char>(0xf9));  // float16 1.5
  raw.push_back(static_cast<char>(0x3e));
  raw.push_back(static_cast<char>(0x00));
  raw.push_back(static_cast<char>(0x61));
  raw.push_back('t');
  raw.push_back(static_cast<char>(0xc1));  // tag 1
  raw.push_back(static_cast<char>(0x18));
  raw.push_back(static_cast<char>(42));
  raw.push_back(static_cast<char>(0x63));
  raw += "arr";
  raw.push_back(static_cast<char>(0x9f));  // indefinite array
  raw.push_back(static_cast<char>(0x01));
  raw.push_back(static_cast<char>(0x02));
  raw.push_back(static_cast<char>(0xff));  // break array
  raw.push_back(static_cast<char>(0xff));  // break map

  struct Doc {
    hosq::Field<"h", types::Float64> h;
    hosq::Field<"t", types::Int64> t;
    hosq::Field<"arr", cursor_test::List<types::Int64>> arr;
  };

  Doc doc;
  const auto err = hosq::detail::parse_value<cbor::Reader<>>(doc, raw);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_DOUBLE_EQ(*doc.h, 1.5);
  EXPECT_EQ(*doc.t, 42);
  EXPECT_EQ(*doc.arr, (std::vector<std::int64_t>{1, 2}));
}

TEST(CborReader, NestedKeyLengthHintKeepsFallbackAtTheFirstKey) {
  struct Row {
    Field<"id", types::Int32> id;
    Field<"is", types::Bool> active;
    Field<"name", cursor_test::Text> name;
  };

  using Rows =
      cursor_test::List<Elem<scan::object | decode::to<Row> | store::assign, encode::value>>;
  const std::string id = "\x62id\x07";
  const std::string flag = "\x62is\xf5";
  const std::string name = R"(dnamebok)";  // text(4) "name", text(2) "ok"
  const std::string start = "\x81\xa3";
  for (const auto& fields :
       {id + flag + name, flag + name + id, name + id + flag, "\x78\x02id\x07" + name + flag}) {
    Rows rows;
    const auto error = hosq::detail::parse_value<cbor::Reader<>>(rows, start + fields);
    ASSERT_FALSE(error) << error.detail;
    ASSERT_EQ(rows.value().size(), 1u);
    EXPECT_EQ(*rows.value()[0].id, 7);
    EXPECT_TRUE(*rows.value()[0].active);
    EXPECT_EQ(*rows.value()[0].name, "ok");
  }
  for (const auto& invalid :
       {start, start + name.substr(0, 3), start + static_cast<char>(0x78), start + name + id + id,
        start + flag + flag + name, start + "\x62ix\x07" + flag + name}) {
    Rows rows;
    EXPECT_TRUE(hosq::detail::parse_value<cbor::Reader<>>(rows, invalid));
  }
}

TEST(CborReader, OrderedNativePrefixResumesAtFirstUnconsumedKey) {
  struct Row {
    hosq::Field<"id", types::Int64> id;
    hosq::Field<"xs", cursor_test::List<types::Int64>> xs;
    hosq::Field<"s", cursor_test::Text> name;
  };

  using Rows =
      cursor_test::List<Elem<scan::object | decode::to<Row> | store::assign, encode::value>>;
  // [ { id:44, xs:[], s:"ok" } ]; the alternatives are non-preferred but valid.
  const std::string first = "\x81\xa3\x62id\x18\x2c";
  const std::string last = R"(asbok)";
  for (const std::string& middle : {std::string("\x62xs\x80"), std::string("\x78\x02xs\x98\x00", 6),
                                    std::string("\x62xs\x9f\xff")}) {
    Rows rows;
    const auto err = hosq::detail::parse_value<cbor::Reader<>>(rows, first + middle + last);
    ASSERT_FALSE(err) << err.detail;
    ASSERT_EQ(rows.value().size(), 1u);
    EXPECT_EQ(*rows.value()[0].id, 44);
    EXPECT_EQ(*rows.value()[0].xs, (std::vector<std::int64_t>{}));
    EXPECT_EQ(*rows.value()[0].name, "ok");
  }
  const auto canonical = first + "\x62xs\x80" + last;
  Rows shallow;
  const auto depth = hosq::detail::parse_value<cbor::Reader<2>>(shallow, canonical);
  EXPECT_EQ(depth.code, ErrorCode::depth_limit_exceeded);
  EXPECT_EQ(depth.offset, 11u);
  Rows invalid;
  const auto utf8 =
      hosq::detail::parse_value<cbor::Reader<>>(invalid, first + "\x62xs\x80\x61s\x61\xff");
  EXPECT_TRUE(utf8);
  EXPECT_EQ(utf8.offset, 14u);
}

TEST(CborReader, TypedSignedArrayChecksBothIntegerLimits) {
  struct Doc {
    hosq::Field<"a", cursor_test::List<types::Int32>> values;
    hosq::Field<"b", types::Int32> other;
  };

  // Opposite schema order; [INT32_MIN, INT32_MAX, -1] and a separate field.
  const std::string raw{
      "\xa2\x61"
      "b"
      "\x01\x61"
      "a"
      "\x83"
      "\x3a\x7f\xff\xff\xff\x1a\x7f\xff\xff\xff\x20",
      18};
  Doc doc;
  const auto err = hosq::detail::parse_value<cbor::Reader<>>(doc, raw);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.other, 1);
  EXPECT_EQ(*doc.values, (std::vector<std::int32_t>{std::numeric_limits<std::int32_t>::min(),
                                                    std::numeric_limits<std::int32_t>::max(), -1}));
  auto below = raw;
  below[8] = static_cast<char>(0x80);
  auto above = raw;
  above[13] = static_cast<char>(0x80);
  for (const auto& invalid : {below, above, raw.substr(0, 10)}) {
    Doc rejected;
    EXPECT_TRUE(hosq::detail::parse_value<cbor::Reader<>>(rejected, invalid));
  }
}

TEST(CborReader, DynamicCollectAcceptsCountHintsWithoutChangingFallback) {
  using Value =
      Elem<scan::array | decode::detail::collect<scan::scalar | decode::detail::number<int>> |
               store::assign,
           noop_encoder>;
  for (const auto raw : {std::string_view{"\x83\x01\x18\x19\x20", 5},
                         std::string_view{"\x9f\x01\x18\x19\x20\xff", 6}}) {
    Value decoded;
    const auto error = hosq::detail::parse_value<cbor::Reader<>>(decoded, raw);
    ASSERT_FALSE(error) << error.detail;
    EXPECT_EQ(decoded.value(), (std::vector<int>{1, 25, -1}));
  }

  const std::string_view oversized{"\x9a\xff\xff\xff\xff\x01", 6};
  cbor::Reader<> reader;
  cbor::Reader<>::state_type state;
  reader.reset(state, oversized);
  ASSERT_TRUE(reader.next_token(state));
  const auto hint = ext::DecodeArraySizeHint<cbor::Reader<>, int>{}(state);
  EXPECT_EQ(hint, 0U);
  EXPECT_EQ(state.pos, 5U);
  EXPECT_EQ(state.token.type, TokenType::ArrayBegin);

  Value decoded;
  const auto error = hosq::detail::parse_value<cbor::Reader<>>(decoded, oversized);
  EXPECT_EQ(error.code, ErrorCode::unexpected_eof);
  EXPECT_EQ(error.offset, oversized.size());
}

TEST(CborReader, ReadsDefiniteTypedFloatArraysIntoShuffledFields) {
  struct Doc {
    hosq::Field<"a", cursor_test::List<types::Float64>> values;
    hosq::Field<"b", types::Int32> other;
  };

  // Each IEEE width exercises a distinct fast path, followed by a check
  // that the cursor must still return the full document to the pipeline.
  const std::string_view raw{
      "\xa2\x61"
      "b"
      "\x18\x19\x61"
      "a"
      "\x83\xf9\x3e\x00\xfa\x40\x20\x00\x00"
      "\xfb\xc0\x08\x00\x00\x00\x00\x00\x00",
      25};
  Doc doc;
  const auto error = hosq::detail::parse_value<cbor::Reader<>>(doc, raw);
  ASSERT_FALSE(error) << error.detail;
  EXPECT_EQ(*doc.other, 25);
  EXPECT_EQ(*doc.values, (std::vector<double>{1.5, 2.5, -3.0}));
  Doc truncated;
  const auto truncated_error =
      hosq::detail::parse_value<cbor::Reader<>>(truncated, raw.substr(0, 24));
  EXPECT_TRUE(truncated_error);

  // Placing a wide encoding of "b" last leaves nine bytes per float available.
  // The single bounds check must still validate every marker and stop before "b".
  auto padded = '\xa2' + std::string(raw.substr(5)) + "ab\x1b" + std::string(7, '\0') + '\x19';
  Doc ordered;
  ASSERT_FALSE(hosq::detail::parse_value<cbor::Reader<>>(ordered, padded));
  EXPECT_EQ(*ordered.values, *doc.values);
  EXPECT_EQ(*ordered.other, 25);
  padded[7] = '\xf5';  // Replace the binary32 marker with true.
  Doc invalid;
  const auto wrong_type = hosq::detail::parse_value<cbor::Reader<>>(invalid, padded);
  EXPECT_EQ(wrong_type.code, ErrorCode::type_mismatch);
  EXPECT_EQ(wrong_type.offset, 7u);
}

TEST(CborReader, ProjectionSkipsUnknownNestedAndValidatesErrors) {
  std::string raw;
  {
    cbor::Writer<> w(raw);
    ASSERT_TRUE(w.write({0, TokenType::ObjectBegin, 0}).empty());
    ASSERT_TRUE(w.write_string("extra"));
    ASSERT_TRUE(w.write({0, TokenType::ArrayBegin, 0}).empty());
    ASSERT_TRUE(w.write_number(1));
    ASSERT_TRUE(w.write_string("skip_me"));
    ASSERT_TRUE(w.write({0, TokenType::ArrayEnd, 0}).empty());
    ASSERT_TRUE(w.write_string("id"));
    ASSERT_TRUE(w.write_number(77));
    ASSERT_TRUE(w.write({0, TokenType::ObjectEnd, 0}).empty());
    ASSERT_TRUE(w.write({0, TokenType::End, 0}).empty());
  }

  struct Proj {
    Entry<Key<"id">,
          Elem<scan::scalar | decode::detail::number<std::uint64_t> | store::assign, noop_encoder>>
        id;
    Field<"extra", Elem<decode::skip, noop_encoder>> extra;
  };

  Proj proj;
  const auto err = hosq::detail::parse_value<cbor::Reader<>>(proj, raw);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*proj.id, 77U);

  // Truncated and trailing data are rejected.
  EXPECT_TRUE(hosq::detail::parse_value<cbor::Reader<>>(proj, raw.substr(0, 3)));
  EXPECT_TRUE(hosq::detail::parse_value<cbor::Reader<>>(proj, raw + std::string(1, '\0')));
}

struct ObserveCountedMember {
  static inline std::vector<int> visits;

  auto operator()(int input) const -> int {
    visits.push_back(input);
    return input;
  }
};

TEST(CountedBinaryReader, ProjectionResumesWithoutReplayingCustomScalarSteps) {
  using Observed =
      Elem<scan::scalar | decode::integer<int> | step<ObserveCountedMember> | store::assign,
           encode::value>;

  struct Row {
    Field<"a", types::Int32> a;
    Entry<Key<"b">, Observed> b;
    Entry<Key<"c">, Observed> c;
  };
  auto check = []<class Reader>(char map_marker, char key_marker) -> void {
    // The declaration-order prefix ends at "a". After "c" has invoked
    // its custom step, the final member can still require the token reader.
    const std::string prefix{map_marker, key_marker, 'a', 1, key_marker, 'c', 3};
    auto parse = [&](char key) -> Error {
      ObserveCountedMember::visits.clear();
      Row row;
      return hosq::detail::parse_value<Reader>(row, prefix + key_marker + key + '\x02');
    };
    ASSERT_FALSE(parse('b'));
    EXPECT_EQ(ObserveCountedMember::visits, (std::vector<int>{3, 2}));
    const auto unknown = parse('x');
    EXPECT_EQ(unknown.code, ErrorCode::unknown_member);
    EXPECT_EQ(unknown.offset, prefix.size() + 1);
    EXPECT_EQ(ObserveCountedMember::visits, (std::vector<int>{3}));
  };

  check.template operator()<cbor::Reader<>>('\xa3', '\x61');
  check.template operator()<msgpack::Reader<>>('\x83', '\xa1');
}

template <class Native, class Bounded>
void check_reserved_binary_rows() {
  struct Row {
    hosq::Field<"name", cursor_test::Text> name;
    hosq::Field<"values", cursor_test::List<types::Int64>> values;
  };

  struct Document {
    hosq::Field<"rows", cursor_test::List<
                            Elem<scan::object | decode::to<Row> | store::assign, encode::value>>>
        rows;
  };

  Document doc;
  auto& rows = *doc.rows;
  rows.resize(40);
  std::string text;
  for (int i = 0; i < 1024; ++i) text += "観!";
  for (auto& row : rows) {
    *row.name = text;
    *row.values = std::vector<std::int64_t>{1, -10000, 3};
  }
  for (bool invalid : {false, true}) {
    if (invalid) (*rows.back().name).back() = '\xff';
    std::string actual, expected;
    const auto a = hosq::dump<Native>(doc, actual);
    const auto b = hosq::dump<Bounded>(doc, expected);
    EXPECT_EQ(a.is_ok(), !invalid);
    EXPECT_EQ(b.is_ok(), !invalid);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(a.code, b.code);
    EXPECT_EQ(a.offset, b.offset);
    EXPECT_EQ(a.detail, b.detail);
    EXPECT_EQ(a.path, b.path);
  }
}

TEST(CountedBinaryWriter, ReservedCborBatchPreservesBytesAndErrors) {
  check_reserved_binary_rows<cbor::Writer<>, cbor::Writer<64, (1u << 24)>>();
}

TEST(CountedBinaryWriter, ReservedMessagePackBatchPreservesBytesAndErrors) {
  check_reserved_binary_rows<msgpack::Writer<>, msgpack::Writer<64, (1u << 24)>>();
}

}  // namespace

namespace {
namespace t = hosq::types;
using PackedReader = hosq::cbor::Reader<>;
using PackedWriter = hosq::cbor::Writer<>;

TEST(CborTypedArray, SchemaChoosesWireRepresentationPerField) {
  struct Reading {
    hosq::Field<"x", hosq::cbor::TypedArray<t::Int16>> x;
    hosq::Field<"y", t::Array<t::Int16>> y;
  };

  const std::string ordinary = "\xa2\x61x\x82\x01\x21\x61y\x80";
  hosq::Document<Reading> doc;
  doc.assign(ordinary);
  ASSERT_FALSE(hosq::parse<PackedReader>(doc));
  std::string wire;
  ASSERT_FALSE(hosq::dump<PackedWriter>(doc, wire));
  const std::string little("\xa2\x61x\xd8\x4d\x44\x01\x00\xfe\xff\x61y\x80", 13);
  const std::string big("\xa2\x61x\xd8\x49\x44\x00\x01\xff\xfe\x61y\x80", 13);
  EXPECT_EQ(wire, std::endian::native == std::endian::little ? little : big);
  for (const auto& input : {little, big}) {
    doc.assign(input);
    ASSERT_FALSE(hosq::parse<PackedReader>(doc));
    ASSERT_EQ((*doc->x).size(), 2u);
    EXPECT_EQ((*doc->x)[1], -2);
    EXPECT_TRUE((*doc->y).empty());
    wire.clear();
    ASSERT_FALSE(hosq::dump<hosq::msgpack::Writer<>>(doc, wire));
    EXPECT_EQ(wire, "\x82\xa1x\x92\x01\xfe\xa1y\x90");
    hosq::Document<> tree;
    tree.assign(input);
    ASSERT_FALSE(hosq::parse<PackedReader>(tree));
    wire.clear();
    ASSERT_FALSE(hosq::dump<PackedWriter>(tree, wire));
    EXPECT_EQ(wire, ordinary);
  }
}

TEST(CborTypedArray, NestedArraysTagOnlyPackedLeaves) {
  struct Rows {
    hosq::Field<"x", t::Array<hosq::cbor::TypedArray<t::Uint8>>> x;
    hosq::Field<"y", t::Array<t::Array<t::Uint8>>> y;
  };

  hosq::Document<Rows> doc;
  doc.assign("\xa2\x61x\x82\x82\x01\x02\x80\x61y\x81\x81\x03");
  ASSERT_FALSE(hosq::parse<PackedReader>(doc));
  std::string wire;
  ASSERT_FALSE(hosq::dump<PackedWriter>(doc, wire));
  EXPECT_EQ(wire, "\xa2\x61x\x82\xd8\x40\x42\x01\x02\xd8\x40\x40\x61y\x81\x81\x03");
  wire.clear();
  using Shallow = hosq::cbor::Writer<hosq::cbor::WriterOptions{.max_depth = 2}>;
  EXPECT_EQ(hosq::dump<Shallow>(doc, wire).code, ErrorCode::depth_limit_exceeded);
}

TEST(CborTypedArray, ShortPayloadsMatchBoundedWriter) {
  struct Rows {
    hosq::Field<"x", t::Array<hosq::cbor::TypedArray<t::Uint8>>> x;
  };

  for (unsigned n = 15; n <= 33; ++n) {
    std::string input = "\xa1\x61x\x81";
    input += n < 24 ? static_cast<char>(0x80 + n) : static_cast<char>(0x98);
    if (n >= 24) input += static_cast<char>(n);
    for (unsigned i = 0; i < n; ++i) input += static_cast<char>(i % 24);
    hosq::Document<Rows> doc;
    doc.assign(input);
    ASSERT_FALSE(hosq::parse<PackedReader>(doc));
    std::string wire, reference;
    using Bounded = hosq::cbor::Writer<64, 128>;
    ASSERT_FALSE(hosq::dump<PackedWriter>(doc, wire));
    ASSERT_FALSE(hosq::dump<Bounded>(doc, reference));
    EXPECT_EQ(wire, reference) << n;
  }
}

TEST(CborReader, ValidatesShortMultibyteDomStrings) {
  hosq::Document<> doc;
  doc.assign("\xa1\x61x\x66\xe0\xa0\x80\xed\x9f\xbf");
  ASSERT_FALSE(hosq::parse<PackedReader>(doc));
  for (const auto* text : {"\xe0\x9f\x80", "\xed\xa0\x80", "\xe1\x80\x7f"}) {
    doc.assign(std::string("\xa1\x61x\x66\xe1\x80\x80") + text);
    EXPECT_EQ(hosq::parse<PackedReader>(doc).code, ErrorCode::invalid_utf8);
  }
}

TEST(CborReader, NestedFloatArrayChecksTruncationAndDepth) {
  struct Grid {
    hosq::Field<"x", t::Array<t::Array<t::Float64>>> x;
  };

  const std::string input = "\xa1\x61x\x82\x80\x81\xfb\x3f\xf0" + std::string(6, '\0');
  hosq::Document<Grid> doc;
  doc.assign(input);
  ASSERT_FALSE(hosq::parse<PackedReader>(doc));
  ASSERT_EQ(doc->x.size(), 2u);
  EXPECT_TRUE(doc->x[0].empty());
  ASSERT_EQ(doc->x[1].size(), 1u);
  EXPECT_EQ(doc->x[1][0], 1.0);
  doc.assign(std::string_view(input).substr(0, input.size() - 1));
  EXPECT_EQ(hosq::parse<PackedReader>(doc).code, ErrorCode::unexpected_eof);
  doc.assign(input);
  using Shallow = hosq::cbor::Reader<2>;
  EXPECT_EQ(hosq::parse<Shallow>(doc).code, ErrorCode::depth_limit_exceeded);
}

TEST(CborTypedArray, PackedElementsAreNumbersEvenWhenTheyResembleContainers) {
  hosq::Document<> tree;
  const std::string_view input("\x83\xd8\x40\x42\xa1\xff\xd8\x50\x42\x3e\x00\xd8\x56\x40", 14);
  tree.assign(input);
  ASSERT_FALSE(hosq::parse<PackedReader>(tree));
  EXPECT_EQ(tree.view()[0][0].as<int>(), 161);
  EXPECT_EQ(tree.view()[0][1].as<int>(), 255);
  EXPECT_EQ(tree.view()[1][0].as<double>(), 1.5);
  EXPECT_EQ(tree.view()[2].size(), 0u);
}

TEST(CborTypedArray, DecodesAllSupportedWidthsAndOrders) {
  for (unsigned tag = 64; tag <= 87; ++tag) {
    if (tag == 76 || tag == 83 || tag == 87) continue;
    SCOPED_TRACE(tag);
    const auto width = 1u << ((tag % 4) + (tag >= 80));
    std::string data(width, tag < 72 ? '\x01' : '\xff');
    if (tag >= 80) {
      data.assign(width, '\0');
      data[0] = width == 2 ? '\x3c' : '\x3f';
      if (width > 2) data[1] = width == 4 ? '\x80' : '\xf0';
    } else if (tag < 72) {
      data.assign(width, '\0');
      data.back() = 1;
    }
    if (tag & 4) std::ranges::reverse(data);
    std::string bytes{'\xd8', static_cast<char>(tag), static_cast<char>(0x40 + width)};
    bytes += data;
    hosq::Document<> tree;
    tree.assign(bytes);
    ASSERT_FALSE(hosq::parse<PackedReader>(tree));
    ASSERT_EQ(tree.view().size(), 1u);
    if (tag >= 80)
      EXPECT_EQ(tree.view()[0].as<double>(), 1.0);
    else
      EXPECT_EQ(tree.view()[0].as<int>(), tag < 72 ? 1 : -1);
  }
}

TEST(CborTypedArray, RejectsMalformedOrUnsupportedPayloads) {
  for (auto bytes : {"\xd8\x41\x41\xff", "\xd8\x42\x44\x01", "\xd8\x40\x80", "\xd8\x40\x5f\xff",
                     "\xd8\x4c\x40", "\xd8\x53\x40", "\xd8\x57\x40", "\xd8\x40\xd8\x40\x40"}) {
    hosq::Document<> tree;
    tree.assign(std::string_view(bytes));
    EXPECT_TRUE(hosq::parse<PackedReader>(tree));
  }
}

}  // namespace
