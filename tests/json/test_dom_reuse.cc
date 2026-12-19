#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>

#include "hosq/format/json/reader.hh"
#include "hosq/hosq.hh"

namespace {

using StrictReader =
    hosq::json::Reader<hosq::json::ParseOption().check_duplication(true).jit(false)>;
using NoJitReader = hosq::json::Reader<hosq::json::ParseOption().jit(false)>;

using namespace hosq;

auto wide_object() -> std::string {
  std::string row = "{";
  for (int i = 0; i < 32; ++i)
    row += "\"field" + std::to_string(i) + "\":" + std::to_string(i) + ",";
  row += R"("n\u006fte":"東京\nend","children":[{},[],[1,2.5,null,false]],)";
  row += R"("id":18446744073709551615,"min":-9223372036854775808})";
  return row;
}

// The input length selects the indexed copy loop on supported machines.
auto wide_array_prefix(const std::string& row) -> std::string {
  std::string input = "[";
  for (int i = 0; i < 180; ++i) input += row + ",";
  return input;
}

TEST(JsonDomReuse, RelocatesChildLinksAndIndependentDeferredStrings) {
  const auto row = wide_object();
  // The source ends one parent. The copy precedes a sibling in another.
  auto input = wide_array_prefix(row) + "[" + row + "],[" + row + ",42],{\"a\":" + row +
               ",\"b\":" + row + "}]";
  ASSERT_GT(input.size(), 65536u);
  Dom actual;
  ASSERT_FALSE(hosq::detail::parse_value<NoJitReader>(actual, std::string_view(input)));
  std::string{}.swap(input);
  EXPECT_EQ(actual[181][0]["note"].as<DomKind::String>(), "東京\nend");
  EXPECT_EQ(actual[180][0]["note"].as<DomKind::String>(), "東京\nend");
  EXPECT_EQ(actual[181][1].as<DomKind::Int64>(), 42);
  EXPECT_EQ(actual[182]["b"]["children"][2][1].as<DomKind::Double>(), 2.5);
  actual[182]["a"]["note"] = "changed";
  EXPECT_EQ(actual[182]["b"]["note"].as<DomKind::String>(), "東京\nend");
}

TEST(JsonDomReuse, ComparesMiddleBytesAndChecksParentDelimiter) {
  const auto row = wide_object();
  const auto prefix = wide_array_prefix(row);
  auto changed = row;
  changed.replace(changed.find(":19,"), 4, ":91,");
  auto input = prefix + changed + "," + row + "]";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<NoJitReader>(doc, std::string_view(input)));
  EXPECT_EQ(doc[180]["field19"].as<DomKind::Int64>(), 91);
  EXPECT_EQ(doc[181]["field19"].as<DomKind::Int64>(), 19);

  for (const auto* suffix : {"x]", ",]", " true]", "]false"}) {
    auto malformed = prefix + row + suffix;
    EXPECT_TRUE(hosq::detail::parse_value<NoJitReader>(doc, std::string_view(malformed)));
    EXPECT_EQ(doc[180]["field19"].as<DomKind::Int64>(), 91);
  }
}

TEST(JsonDomReuse, RejectsEquivalentKeysInOtherwiseMatchingObject) {
  const auto row = wide_object();
  auto duplicate = row;
  duplicate.replace(duplicate.find("field19"), 7, "field18");
  auto escaped = row;
  escaped.replace(escaped.find("field19"), 7, "field\\u0031\\u0038");
  for (const auto& last : {duplicate, escaped}) {
    auto input = wide_array_prefix(row) + last + "]";
    Dom doc;
    const auto error = hosq::detail::parse_value<StrictReader>(doc, std::string_view(input));
    EXPECT_EQ(error.code, ErrorCode::duplicate_member);
    EXPECT_TRUE(doc.empty());
  }
}

TEST(JsonDomReuse, ChangingSingleKeysKeepTheirSpellingAndScope) {
  struct Row {
    const char* text;
    std::string_view key;
  };

  for (auto [row, key] :
       {Row{.text = R"({"ix":1})", .key = "ix"}, Row{.text = R"({"":2})", .key = ""},
        Row{.text = R"({"abcdefghijklm":3})", .key = "abcdefghijklm"},
        Row{.text = R"({"語":"字"})", .key = "語"}, Row{.text = R"({"\u0069d":4})", .key = "id"},
        Row{.text = R"({"a":2,"b":3})", .key = "b"}}) {
    const std::string wire = std::string(R"([{"id":0},)") + row + R"(,{"id":5}])";
    for (bool borrow : {false, true}) {
      auto input = wire;
      Dom doc;
      const auto err = borrow
                           ? hosq::detail::parse_value<StrictReader>(doc, input.data(), input.size())
                           : hosq::detail::parse_value<StrictReader>(doc, std::string_view(input));
      ASSERT_FALSE(err);
      doc.compact();
      input.clear();
      EXPECT_FALSE(doc[1][key].empty());
      EXPECT_EQ(doc[2]["id"].as<DomKind::Int64>(), 5);
    }
  }
}

TEST(JsonDomReuse, OrderedScalarWidthAndFallback) {
  for (int width : {8, 9, 16, 17}) {
    std::string row = "{";
    for (int k = 1; k < width; ++k)
      row += "\"k" + std::to_string(k) + "\":" + std::to_string(k) + ",";
    auto prefix = "[" + row + R"("end":0},)" + row + R"("end":1},)" + row;
    for (const auto* last : {R"("end":2)", R"("alt":"語\n")", R"("a":[42])", R"("k\u0031":3)"}) {
      auto input = prefix + last + "}]";
      Dom doc;
      auto err = hosq::detail::parse_value<StrictReader>(doc, std::string_view(input));
      if (std::string_view(last).starts_with(R"("k)")) {
        EXPECT_EQ(err.code, ErrorCode::duplicate_member);
      } else {
        ASSERT_FALSE(err);
        EXPECT_EQ(doc[2].size(), static_cast<std::size_t>(width));
      }
    }
  }
}

TEST(JsonDomReuse, SparseSamplesCanPrecedeDenseTail) {
  std::string input = "[\"" + std::string(std::size_t{1024} * 1024, 'a') + "\"";
  for (int i = 0; i < 20000; ++i) input += ",0";
  input += ",[42]]";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<NoJitReader>(doc, std::string_view(input)));
  ASSERT_EQ(doc.size(), 20002u);
  EXPECT_EQ(doc[20001].size(), 1u);
}

}  // namespace
