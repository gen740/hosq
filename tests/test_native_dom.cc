#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

#include "hosq/format/bson/reader.hh"
#include "hosq/format/cbor/reader.hh"
#include "hosq/format/flexbuffers/reader.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/msgpack/reader.hh"
#include "hosq/format/toml/reader.hh"
#include "hosq/format/yaml/reader.hh"
#include "hosq/hosq.hh"

namespace {

using namespace hosq;
using namespace std::string_view_literals;

auto little(std::uint64_t value, unsigned n = 4) -> std::string {
  std::string bytes;
  for (unsigned i = 0; i < n; ++i) bytes += static_cast<char>(value >> (8 * i));
  return bytes;
}

template <class Reader>
auto read(Document<>& doc, std::string_view input) -> Error {
  doc.reset();
  doc.assign(input);
  return parse<Reader>(doc);
}

TEST(NativeDom, FlexPairRunsResumeAtDifferentTagsAndCheckEveryOffset) {
  Document<> doc;
  for (unsigned type : {10u, 13u, 18u}) {
    SCOPED_TRACE(type);
    // Multiple offsets refer to the same pair. A final scalar stops the run.
    std::string wire = type == 18 ? "" : little(2);
    auto start = wire.size();
    wire += little(std::bit_cast<std::uint32_t>(1.5f));
    wire += little(std::bit_cast<std::uint32_t>(-2.5f));
    if (type == 10) wire += "\x0e\x0e"sv;
    wire += '\x09';
    const auto offsets = wire.size();
    for (int i = 0; i < 8; ++i) wire += static_cast<char>(wire.size() - start);
    wire += '\x07';
    wire.append(8, static_cast<char>((type << 2) | 2));
    wire += "\x04\x12\x28\x01"sv;
    ASSERT_FALSE(read<flexbuffers::Reader<>>(doc, wire));
    ASSERT_EQ(doc.view().size(), 9u);
    for (int i = 0; i < 8; ++i) {
      ASSERT_EQ(doc.view()[i].size(), 2u);
      EXPECT_EQ(doc.view()[i][0].as<double>(), 1.5);
      EXPECT_EQ(doc.view()[i][1].as<double>(), -2.5);
    }
    EXPECT_EQ(doc.view()[8].as<int>(), 7);
    EXPECT_EQ(read<flexbuffers::Reader<1>>(doc, wire).code, ErrorCode::depth_limit_exceeded);
    wire[offsets + 6] = static_cast<char>(0xff);
    EXPECT_EQ(read<flexbuffers::Reader<>>(doc, wire).code, ErrorCode::invalid_length);
  }
}

TEST(NativeDom, FlexTypedVectorsDoNotReadAnElementTypeTable) {
  Document<> doc;
  // The bytes after each typed payload are deliberately unrelated to its type.
  std::string wire =
      little(4, 8) + little(0, 8) + little(1, 8) + little(2, 8) + little(UINT64_MAX, 8);
  wire += "\x01\x21\x33\x02\x28\x01"sv;
  ASSERT_FALSE(read<flexbuffers::Reader<>>(doc, wire));
  EXPECT_EQ(doc.view()[0][2].kind(), DomKind::Int64);
  EXPECT_EQ(doc.view()[0][3].as<DomKind::Uint64>(), std::numeric_limits<std::uint64_t>::max());
  ASSERT_FALSE(read<flexbuffers::Reader<>>(doc, "\x04\x01\0\x01\0\x01\x05\x90\x02\x28\x01"sv));
  EXPECT_EQ(doc.view()[0][0].as<bool>(), true);
  EXPECT_EQ(doc.view()[0][3].as<bool>(), false);
  EXPECT_EQ(read<flexbuffers::Reader<>>(doc, "\x02\x01\x02\x01\x03\x34\x02\x28\x01"sv).code,
            ErrorCode::invalid_type_marker);
}

TEST(NativeDom, CborMixedContainersTagsAndBreaks) {
  Document<> doc;
  auto wire =
      "\xbf\x61x\x9f\xc1\xd8\x4d\x44\xff\xff\x02\x00\xf9\x3e\0\xf7\xbf\xff\xff\x61y\x07\xff"sv;
  ASSERT_FALSE(read<cbor::Reader<>>(doc, wire));
  const auto x = doc.view()["x"];
  ASSERT_EQ(x.size(), 4u);
  EXPECT_EQ(x[0][0].as<int>(), -1);
  EXPECT_EQ(x[0][1].as<int>(), 2);
  EXPECT_EQ(x[1].as<double>(), 1.5);
  EXPECT_EQ(x[2].kind(), DomKind::Null);
  EXPECT_EQ(x[3].kind(), DomKind::Object);
  EXPECT_EQ(x[3].size(), 0u);
  EXPECT_EQ(doc.view()["y"].as<int>(), 7);
  EXPECT_EQ(read<cbor::Reader<2>>(doc, wire).code, ErrorCode::depth_limit_exceeded);
  EXPECT_TRUE(read<cbor::Reader<>>(doc, wire.substr(0, wire.size() - 1)));
  EXPECT_TRUE(read<cbor::Reader<>>(doc, "\xbf\x01\xff"sv));
  EXPECT_TRUE(read<cbor::Reader<>>(doc, "\x81\xd8\x41\x41\x01"sv));
  EXPECT_TRUE(read<cbor::Reader<>>(doc, "\x81\xd8\x40\xc1\x40"sv));
  EXPECT_TRUE(read<cbor::Reader<>>(doc, "\x81\x9b\xff\xff\xff\xff\xff\xff\xff\xff\xff"sv));
}

TEST(NativeDom, RealPairRunsStopBeforeMixedValuesAndRespectDepth) {
  Document<> doc;
  auto check = [&]<class Reader, class Shallow>(std::string wire, std::string_view pair) -> void {
    for (int i = 0; i < 12; ++i) wire += pair;
    wire += '\x07';
    ASSERT_FALSE(read<Reader>(doc, wire));
    auto root = doc.view();
    ASSERT_EQ(root.size(), 13u);
    EXPECT_EQ(root[11][0].as<double>(), 1.);
    EXPECT_EQ(root[11][1].as<double>(), -2.);
    EXPECT_EQ(root[12].as<int>(), 7);
    EXPECT_EQ(read<Shallow>(doc, wire).code, ErrorCode::depth_limit_exceeded);
    wire.resize(wire.size() - 2);
    EXPECT_TRUE(read<Reader>(doc, wire));
  };
  check.template operator()<cbor::Reader<>, cbor::Reader<1>>("\x8d",
                                                             "\x82\xfa\x3f\x80\0\0\xfa\xc0\0\0\0"sv);
  check.template operator()<msgpack::Reader<>, msgpack::Reader<1>>(
      "\x9d", "\x92\xcb\x3f\xf0\0\0\0\0\0\0\xcb\xc0\0\0\0\0\0\0\0"sv);
}

TEST(NativeDom, BsonRealPairRequiresBothArrayIndices) {
  Document<> doc;
  std::string wire = little(35) + std::string("\x04v\0"sv) + little(27);
  wire += "\x01\x30\0"sv;
  wire += little(std::bit_cast<std::uint64_t>(1.), 8);
  wire += "\x01\x31\0"sv;
  wire += little(std::bit_cast<std::uint64_t>(-2.), 8);
  wire += "\0\0"sv;
  ASSERT_FALSE(read<bson::Reader<>>(doc, wire));
  EXPECT_EQ(doc.view()["v"][1].as<double>(), -2.);
  wire[23] = '2';
  EXPECT_TRUE(read<bson::Reader<>>(doc, wire));
}

TEST(NativeDom, MessagePackExtensionsAndTimestampsKeepEarlierPayloads) {
  Document<> doc;
  const auto wire =
      "\x98\xa2hi\xd4\xfe!\xd6\xff\0\0\0\x07\xd7\xff\0\0\0\x04\0\0\0\x09"
      "\xc7\x0c\xff\0\0\0\x02\xff\xff\xff\xff\xff\xff\xff\xff"
      "\xc8\0\x01\x05?\xc9\0\0\0\0\x07\xa2ok"sv;
  for (int i = 0; i < 2; ++i) {
    ASSERT_FALSE(read<msgpack::Reader<>>(doc, wire));
    auto root = doc.view();
    ASSERT_EQ(root.size(), 8u);
    EXPECT_EQ(root[0].as<DomKind::String>(), "hi");
    EXPECT_EQ(root[1].as<DomKind::Extension>(), (ExtensionValue{-2, {std::byte{'!'}}}));
    EXPECT_EQ(root[2].as<DomKind::Instant>(), (InstantValue{7, 0}));
    EXPECT_EQ(root[3].as<DomKind::Instant>(), (InstantValue{9, 1}));
    EXPECT_EQ(root[4].as<DomKind::Instant>(), (InstantValue{-1, 2}));
    EXPECT_EQ(root[5].as<DomKind::Extension>(), (ExtensionValue{5, {std::byte{'?'}}}));
    EXPECT_EQ(root[6].as<DomKind::Extension>(), (ExtensionValue{7, {}}));
    EXPECT_EQ(root[7].as<DomKind::String>(), "ok");
  }
  EXPECT_TRUE(read<msgpack::Reader<>>(doc, "\x91\xd4\xff\0"sv));
  EXPECT_TRUE(read<msgpack::Reader<>>(doc, "\x91\xd7\xff\xff\xff\xff\xff\0\0\0\0"sv));
  EXPECT_TRUE(read<msgpack::Reader<>>(doc, "\x91\xc9\xff\xff\xff\xff\0"sv));
}

TEST(NativeDom, BsonNativePayloadsPreserveOrderAndSubtype) {
  auto wrap = [](std::string body) -> std::string { return little(body.size() + 5) + body + '\0'; };
  Document<> doc;
  const auto wire = wrap(std::string("\x07i\0"sv) + std::string(12, 'i') + std::string("\x13p\0"sv) +
                         std::string(16, 'p') + std::string("\x09t\0"sv) + little(UINT64_MAX, 8) +
                         std::string("\x11s\0"sv) + little(3) + little(9) +
                         std::string("\x05v\0"sv) + little(6) + '\x02' + little(2) + "hi");
  ASSERT_FALSE(read<bson::Reader<>>(doc, wire));
  EXPECT_EQ(doc.view()["t"].as<DomKind::Instant>(), (InstantValue{-1, 999000000}));
  EXPECT_EQ(doc.view()["s"].as<DomKind::BsonTimestamp>(), (BsonTimestampValue{9, 3}));
  auto id = doc.view()["i"].as<DomKind::ObjectId>();
  auto decimal = doc.view()["p"].as<DomKind::Decimal128>();
  auto bin = doc.view()["v"].as<DomKind::Binary>();
  ASSERT_TRUE(id && decimal && bin);
  EXPECT_EQ(id->bytes.back(), std::byte{'i'});
  EXPECT_EQ(decimal->bytes.front(), std::byte{'p'});
  EXPECT_EQ(bin->subtype, 2);
  EXPECT_EQ(bin->value.size(), 2u);
  EXPECT_TRUE(read<bson::Reader<>>(
      doc, wrap(std::string("\x05v\0"sv) + little(6) + '\x02' + little(3) + "hi")));
}

TEST(NativeDom, TomlDatesQuotedKeysAndOwnedStringsInTables) {
  Document<> doc;
  auto input =
      "a=\"A\\tB\"\n[items]\nwhen=2024-02-29 01:02:03-00:00\n'n'=0xFE_ED\n"
      "values=[1979-05-27,07:32:00,1979-05-27T07:32:00]\n"
      "[[rows]]\ntext='''a\r\nb'''\n[[rows]]\ntext=\"\\u2603\"\n"sv;
  ASSERT_FALSE(read<toml::Reader<>>(doc, input));
  auto table = doc.view()["items"];
  EXPECT_EQ(doc.view()["a"].as<DomKind::String>(), "A\tB");
  EXPECT_EQ(table["n"].as<int>(), 65261);
  auto when = table["when"].as<DomKind::OffsetDateTime>();
  ASSERT_TRUE(when);
  EXPECT_TRUE(when->negative_zero_offset);
  EXPECT_EQ(table["values"][0].kind(), DomKind::LocalDate);
  EXPECT_EQ(table["values"][1].kind(), DomKind::LocalTime);
  EXPECT_EQ(table["values"][2].kind(), DomKind::LocalDateTime);
  EXPECT_EQ(doc.view()["rows"][0]["text"].as<DomKind::String>(), "a\nb");
  EXPECT_EQ(doc.view()["rows"][1]["text"].as<DomKind::String>(), "☃");
  ASSERT_FALSE(read<toml::Reader<>>(doc, "x = [\"one\", # comment\n \"\", 42, 'four', ]"));
  EXPECT_EQ(doc.view()["x"][1].as<DomKind::String>(), "");
  EXPECT_EQ(doc.view()["x"][2].as<int>(), 42);
  EXPECT_EQ(doc.view()["x"][3].as<DomKind::String>(), "four");
  EXPECT_TRUE(read<toml::Reader<>>(doc, "[a]\nx=1\n[a]\nx=2"));
  EXPECT_TRUE(read<toml::Reader<>>(doc, "x=[1__2]"));
  EXPECT_TRUE(read<toml::Reader<>>(doc, "x=2023-02-29"));
  EXPECT_TRUE(read<toml::Reader<>>(doc, "x=00:00:00.1234567891"));
}

TEST(NativeDom, YamlExplicitTagsPairsAndAliases) {
  Document<> doc;
  ASSERT_FALSE(read<yaml::Reader<>>(doc,
                                    "v: &a [!!str 123, !!float \"1.25\", !!null ~]\n"
                                    "x: [*a, *a, key: !!bool true, !!seq [1.25, -0.5e2]]\n"));
  auto x = doc.view()["x"];
  EXPECT_EQ(x[0][0].as<DomKind::String>(), "123");
  EXPECT_EQ(x[1][1].as<double>(), 1.25);
  EXPECT_EQ(x[1][2].kind(), DomKind::Null);
  EXPECT_EQ(x[2]["key"].as<bool>(), true);
  EXPECT_EQ(x[3][1].as<double>(), -50.);
  EXPECT_TRUE(read<yaml::Reader<>>(doc, "[!!int hello]"));
  EXPECT_TRUE(read<yaml::Reader<>>(doc, "[!!seq 1]"));
  EXPECT_TRUE(read<yaml::Reader<>>(doc, "&a [*a]"));
  EXPECT_TRUE(read<yaml::Reader<2>>(doc, "v: &a [1]\nx: [*a]"));
}

TEST(NativeDom, YamlCompactBlockSequenceKeepsColumnsAndSiblings) {
  Document<> doc;
  constexpr auto input = "- - -1.5\n  - 2\n- |-\n  one\n  two\n- >\n  three\n  four\n- 5\n"sv;
  ASSERT_FALSE(read<yaml::Reader<>>(doc, input));
  EXPECT_EQ(doc.view()[0][0].as<double>(), -1.5);
  EXPECT_EQ(doc.view()[0][1].as<int>(), 2);
  EXPECT_EQ(doc.view()[1].as<DomKind::String>(), "one\ntwo");
  EXPECT_EQ(doc.view()[2].as<DomKind::String>(), "three four\n");
  EXPECT_EQ(doc.view()[3].as<int>(), 5);
  EXPECT_TRUE(read<yaml::Reader<1>>(doc, input));
}

TEST(NativeDom, JsonScalarRootsAreBoundedAndRequireDocumentEnd) {
  Document<> doc;
  ASSERT_FALSE(read<json::Reader<>>(doc, " \t\"a\\nb\\u2603\"\r\n"));
  EXPECT_EQ(doc.view().as<DomKind::String>(), "a\nb☃");
  ASSERT_FALSE(read<json::Reader<>>(doc, " false "));
  EXPECT_EQ(doc.view().as<bool>(), false);
  ASSERT_FALSE(read<json::Reader<>>(doc, "18446744073709551615"));
  EXPECT_EQ(doc.view().as<DomKind::Uint64>(), std::numeric_limits<std::uint64_t>::max());
  ASSERT_FALSE(read<json::Reader<>>(doc, "-9223372036854775808"));
  EXPECT_EQ(doc.view().as<DomKind::Int64>(), std::numeric_limits<std::int64_t>::min());
  ASSERT_FALSE(read<json::Reader<>>(doc, "-1.25e-3"));
  EXPECT_EQ(doc.view().as<double>(), -1.25e-3);
  EXPECT_TRUE(read<json::Reader<>>(doc, "00"));
  EXPECT_TRUE(read<json::Reader<>>(doc, "0.5.0"));
  EXPECT_TRUE(read<json::Reader<>>(doc, "1.e1"));
  EXPECT_TRUE(read<json::Reader<>>(doc, "\"a\"1"));
  EXPECT_TRUE(read<json::Reader<>>(doc, "\"a\\uD800\""));
  EXPECT_TRUE(read<json::Reader<>>(doc, "\"a"));
}

}  // namespace
