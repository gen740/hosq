#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

#include "hosq/format/bson/reader.hh"
#include "hosq/format/bson/writer.hh"
#include "hosq/format/cbor/reader.hh"
#include "hosq/format/cbor/writer.hh"
#include "hosq/format/flexbuffers/reader.hh"
#include "hosq/format/flexbuffers/writer.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/msgpack/reader.hh"
#include "hosq/format/msgpack/writer.hh"
#include "hosq/format/toml/reader.hh"
#include "hosq/format/yaml/reader.hh"
#include "hosq/format/yaml/writer.hh"
#include "hosq/hosq.hh"

namespace {

using namespace hosq;

template <class T>
struct Grid {
  Field<"grid", types::Array<types::Array<T>>> grid;
  Field<"tail", types::Int32> tail;
};

template <class R, class W>
void check_nested_arrays() {
  Document<> src;
  Document<Grid<types::Float64>> doc;
  auto load = [&](std::string_view input) -> void {
    src.assign(input);
    ASSERT_FALSE(parse<json::Reader<>>(src));
    std::string wire;
    ASSERT_FALSE(dump<W>(*src, wire));
    doc.assign(wire);
  };
  for (int pass = 0; pass < 2; ++pass) {
    ASSERT_NO_FATAL_FAILURE(load(R"({"grid":[[],[0.5,1.5],[0.5,1.5,2.5],[0.5,1.5,2.5,3.5],)"
                                 R"([0.5,1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5,9.5,10.5]],"tail":7})"));
    ASSERT_FALSE(parse<R>(doc));
    const auto& rows = *doc->grid;
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_TRUE(rows[0].empty());
    for (std::size_t i = 1; i < rows.size(); ++i) {
      const auto size = i == 4 ? 11u : i + 1;
      ASSERT_EQ(rows[i].size(), size);
      for (std::size_t j = 0; j < size; ++j)
        EXPECT_EQ(rows[i][j], static_cast<double>(j) + 0.5) << i << " " << j;
    }
    EXPECT_EQ(*doc->tail, 7);
    ASSERT_NO_FATAL_FAILURE(load(R"({"grid":[[0.5],[1.5,2.5,"bad",4.5]],"tail":9})"));
    EXPECT_TRUE(parse<R>(doc));
  }
}

TEST(DocumentArrays, NestedVectorsLeaveTheNextMemberReadable) {
  check_nested_arrays<bson::Reader<>, bson::Writer<>>();
  check_nested_arrays<cbor::Reader<>, cbor::Writer<>>();
  check_nested_arrays<msgpack::Reader<>, msgpack::Writer<>>();
  check_nested_arrays<flexbuffers::Reader<>, flexbuffers::Writer<>>();
}

template <class R, class W>
void check_text_pairs() {
  Document<> src;
  src.assign(R"({"":"雪","a":"first","a":"second","b":""})");
  ASSERT_FALSE(parse<json::Reader<>>(src));
  std::string bytes;
  ASSERT_FALSE(dump<W>(*src, bytes));
  Document<types::Mapping<types::String, types::String>> doc;
  doc.assign(bytes);
  ASSERT_FALSE(parse<R>(doc));
  const auto& entries = doc->value().entries();
  ASSERT_EQ(entries.size(), 4u);
  EXPECT_TRUE(entries[0].first.empty());
  EXPECT_EQ(entries[0].second, "雪");
  EXPECT_EQ(entries[1].first, entries[2].first);
  EXPECT_EQ(entries[2].second, "second");
  EXPECT_TRUE(entries[3].second.empty());
  const auto offset = bytes.find("second");
  ASSERT_NE(offset, std::string::npos);
  bytes[offset] = static_cast<char>(0xff);
  doc.assign(bytes);
  EXPECT_EQ(parse<R>(doc).code, ErrorCode::invalid_utf8);
  bytes[offset] = 's';
  doc.assign(std::string_view(bytes).substr(0, bytes.size() - 1));
  EXPECT_TRUE(parse<R>(doc));
}

TEST(DocumentArrays, CountedTextMapsPreservePairsAndValidateEveryString) {
  check_text_pairs<msgpack::Reader<>, msgpack::Writer<>>();
  check_text_pairs<cbor::Reader<>, cbor::Writer<>>();
}

TEST(DocumentArrays, ValidatedElementsStillRunTheirOwnPipeline) {
  using One =
      Elem<scan::scalar | decode::integer<int> | validate::match<1> | store::assign, encode::value>;
  Document<> src;
  src.assign(R"({"grid":[[1],[1,2]],"tail":7})");
  ASSERT_FALSE(parse<json::Reader<>>(src));
  auto check = [&]<class R, class W>() -> void {
    std::string bytes;
    ASSERT_FALSE(dump<W>(*src, bytes));
    Document<Grid<One>> doc;
    doc.assign(bytes);
    EXPECT_EQ(parse<R>(doc).code, ErrorCode::invalid_choice);
  };
  check.template operator()<msgpack::Reader<>, msgpack::Writer<>>();
  check.template operator()<cbor::Reader<>, cbor::Writer<>>();
  check.template operator()<bson::Reader<>, bson::Writer<>>();
  check.template operator()<yaml::Reader<>, yaml::Writer<>>();
}

TEST(DocumentArrays, JsonCompactPairsCanAlternateWithOtherShapes) {
  Document<Grid<types::Float64>> doc;
  doc.assign(R"({"grid":[[-0.0,2.5],[1.0,2.0,3.0],[],[ 4.0, 5e-1 ],[6.5,7.0]],"tail":7})");
  ASSERT_FALSE(parse<json::Reader<>>(doc));
  const auto& rows = *doc->grid;
  ASSERT_EQ(rows.size(), 5u);
  ASSERT_EQ(rows[0].size(), 2u);
  EXPECT_TRUE(std::signbit(rows[0][0]));
  EXPECT_EQ(rows[0][1], 2.5);
  ASSERT_EQ(rows[1].size(), 3u);
  EXPECT_EQ(rows[1][2], 3.0);
  EXPECT_TRUE(rows[2].empty());
  ASSERT_EQ(rows[3].size(), 2u);
  EXPECT_EQ(rows[3][1], 0.5);
  ASSERT_EQ(rows[4].size(), 2u);
  EXPECT_EQ(rows[4][0], 6.5);
  EXPECT_EQ(*doc->tail, 7);
  doc.assign(R"({"grid":[[1.0,2.0,],[3.0,4.0]],"tail":7})");
  EXPECT_TRUE(parse<json::Reader<>>(doc));
}

TEST(DocumentArrays, JsonKeepsThePlainPrefixWhenDecodingEscapes) {
  struct Row {
    Field<"name", types::String> name;
  };

  struct Batch {
    Field<"rows", types::Array<Row>> rows;
  };

  Document<Batch> doc;
  const std::string prefix(257, 'x');
  const auto text = R"({"rows":[{"name":")" + prefix +
                    R"(\t\/\\\"\b\f\n\r\u96ea\uD83D\uDE00"},{"name":"plain"}]})";
  doc.assign(text);
  ASSERT_FALSE(parse<json::Reader<>>(doc));
  ASSERT_EQ((*doc->rows).size(), 2u);
  EXPECT_EQ(*(*doc->rows)[0].name, prefix + "\t/\\\"\b\f\n\r雪😀");
  EXPECT_EQ(*(*doc->rows)[1].name, "plain");
  auto bad = text;
  bad.at(bad.find('/')) = static_cast<char>(0xff);
  doc.assign(bad);
  EXPECT_TRUE(parse<json::Reader<>>(doc));
  doc.assign(std::string_view(text).substr(0, text.size() - 1));
  EXPECT_TRUE(parse<json::Reader<>>(doc));
}

TEST(DocumentArrays, CborTypedAndIndefiniteRowsShareAParent) {
  // Signed 16-bit little endian, big endian, then an indefinite array.
  const std::string_view bytes(
      "\x83\xd8\x4d\x44\x01\x00\xfe\xff"
      "\xd8\x49\x42\x00\x03\x9f\x04\xff",
      16);
  Document<types::Array<types::Array<types::Int16>>> doc;
  doc.assign(bytes);
  ASSERT_FALSE(parse<cbor::Reader<>>(doc));
  ASSERT_EQ(doc->value().size(), 3u);
  ASSERT_EQ(doc->value()[0].size(), 2u);
  EXPECT_EQ(doc->value()[0][0], 1);
  EXPECT_EQ(doc->value()[0][1], -2);
  ASSERT_EQ(doc->value()[1].size(), 1u);
  EXPECT_EQ(doc->value()[1][0], 3);
  ASSERT_EQ(doc->value()[2].size(), 1u);
  EXPECT_EQ(doc->value()[2][0], 4);
}

TEST(DocumentArrays, YamlFloatingRowsRejectIntegerEvents) {
  Document<Grid<types::Float64>> doc;
  doc.assign("grid: [[1.5, 2.5], [3.5, 4]]\ntail: 7\n");
  const auto error = parse<yaml::Reader<>>(doc);
  EXPECT_EQ(error.code, ErrorCode::type_mismatch);
  EXPECT_EQ(error.offset, 25u);
}

TEST(DocumentArrays, YamlAliasesAndDedentsResumeAtTheNextLine) {
  Document<Grid<types::Int32>> doc;
  doc.assign("grid:\n  - &row [1, 2]\n  - *row\n  -\n    - 3\n    - 4\n  # gap\n  - [5]\ntail: 7\n");
  ASSERT_FALSE(parse<yaml::Reader<>>(doc));
  const auto& rows = *doc->grid;
  ASSERT_EQ(rows.size(), 4u);
  ASSERT_EQ(rows[1].size(), 2u);
  EXPECT_EQ(rows[1][1], 2);
  ASSERT_EQ(rows[2].size(), 2u);
  EXPECT_EQ(rows[2][1], 4);
  ASSERT_EQ(rows[3].size(), 1u);
  EXPECT_EQ(rows[3][0], 5);
  EXPECT_EQ(*doc->tail, 7);
}

TEST(DocumentArrays, TomlSeparatorsAllowCommentsAndTrailingCommas) {
  Document<Grid<types::Int32>> doc;
  doc.assign("grid = [ [1, 2, # more\r\n 3, ], [4,\t5,6], ]\ntail = 7\n");
  ASSERT_FALSE(parse<toml::Reader<>>(doc));
  const auto& rows = *doc->grid;
  ASSERT_EQ(rows.size(), 2u);
  ASSERT_EQ(rows[0].size(), 3u);
  ASSERT_EQ(rows[1].size(), 3u);
  EXPECT_EQ(rows[0][2], 3);
  EXPECT_EQ(rows[1][2], 6);
  EXPECT_EQ(*doc->tail, 7);
  doc.assign("grid = [[1, , 3]]\ntail = 7\n");
  EXPECT_TRUE(parse<toml::Reader<>>(doc));
}

}  // namespace
