#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "../support/json_tokens.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/hosq.hh"

namespace {

using StrictReader =
    hosq::json::Reader<hosq::json::ParseOption().check_duplication(true).jit(false)>;
using NoJitReader = hosq::json::Reader<hosq::json::ParseOption().jit(false)>;

TEST(JsonDomString, AdjacentEscapesAndUtf8AtBlockEnds) {
  using namespace hosq;
  for (int n : {0, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 513}) {
    const std::string prefix(n, 'x');
    const auto raw = prefix + R"(\n\r\t\"\\文\uD83D\uDE00é\n)";
    const auto decoded = prefix + "\n\r\t\"\\文😀é\n";
    for (bool borrow : {false, true}) {
      Dom doc;
      auto read = [&](std::string& input) -> Error {
        return borrow ? hosq::detail::parse_value<StrictReader>(doc, input.data(), input.size())
                      : hosq::detail::parse_value<StrictReader>(doc, std::string_view(input));
      };
      auto input = R"({"s":")" + raw + "\"}";
      ASSERT_FALSE(read(input)) << n;
      if (!borrow) input.assign(input.size(), '#');
      for (int i = 0; i != 2; ++i) EXPECT_EQ(doc["s"].as<DomKind::String>(), decoded) << n;
      auto dup = "{\"" + raw + "\":0,\"" + raw.substr(0, raw.size() - 2) + "\\u000a\":1}";
      EXPECT_EQ(read(dup).code, ErrorCode::duplicate_member) << n;
      for (const char* bad : {"\\q", "\\uD800", "\x01", "\x80", "\xe0\x80", "\xf4\x90\x80\x80"}) {
        auto invalid = "[\"" + raw + bad + "\"]";
        EXPECT_TRUE(read(invalid)) << n;
      }
    }
  }
}

TEST(JsonDomLiteral, CompleteSpellingInRecordsAndAtEndOfInput) {
  using namespace hosq;
  const auto prefix = std::string(R"([{"v":true},{"v":)");
  const auto padding = R"(},")" + std::string(520, 'x') + R"(",)";
  for (bool borrow : {false, true}) {
    const auto read = [borrow](auto& doc, std::string& input) -> auto {
      return borrow ? hosq::detail::parse_value<NoJitReader>(doc, input.data(), input.size())
                    : hosq::detail::parse_value<NoJitReader>(doc, std::string_view(input));
    };
    auto input = prefix + "false" + padding + "null]";
    Dom doc;
    ASSERT_FALSE(read(doc, input));
    EXPECT_EQ(doc[0]["v"].as<DomKind::Bool>(), true);
    EXPECT_EQ(doc[1]["v"].as<DomKind::Bool>(), false);
    EXPECT_TRUE(doc[3].is<DomKind::Null>());
    for (const char* bad : {"tru", "trux", "true0", "fals", "falsE", "nul", "nullx"}) {
      auto row = prefix + bad + padding + "null]";
      auto last = prefix + "false" + padding + bad + "]";
      EXPECT_TRUE(read(doc, row)) << bad;
      EXPECT_TRUE(read(doc, last)) << bad;
    }
  }
}

TEST(JsonDomNumber, ShortFractionsRequireACompleteToken) {
  using namespace hosq;
  const std::string input = R"({"samples":[-7.0,0.25,-0.125,1.23e2,1.2345,123456789012.375,)"
                            R"(1234567890123.125,0.000001,2.5 ],"tail":[true,{"a":1}]})";
  Dom expected;
  ASSERT_FALSE(hosq::detail::parse_value<test::JsonTokens>(expected, std::string_view(input)));
  Document<> doc;
  doc.assign(input);
  ASSERT_FALSE(parse<NoJitReader>(doc));
  EXPECT_EQ(*doc, expected);
  auto wire = input;
  Dom borrowed;
  ASSERT_FALSE(hosq::detail::parse_value<NoJitReader>(borrowed, wire.data(), wire.size()));
  EXPECT_EQ(borrowed, expected);
  for (auto invalid : {"[1.,0]", "[1.2x,0]", "[1.23e,0]", "[1.234e+,0]"}) {
    doc.assign(invalid);
    EXPECT_TRUE(parse<NoJitReader>(doc));
  }
}

TEST(JsonDomRecord, MixedArrayResumesAfterSpeculativeSlabGrowth) {
  using namespace hosq;
  // The third row looks like a numeric array until after several slab
  // expansions. Resuming it must preserve both the row and parent links.
  std::string wire = R"({"rows":[{"v":[1],"n":1},{"v":[2],"n":2},{"v":[)";
  for (int i = 0; i < 256; ++i) wire += "3,";
  wire += R"({"tail":[]},false],"n":3},{"n":4,"v":[]}],"after":[{},5]})";
  Dom expected;
  ASSERT_FALSE(hosq::detail::parse_value<test::JsonTokens>(expected, std::string_view(wire)));
  for (bool borrow : {false, true}) {
    auto input = wire;
    Dom actual{16};
    ASSERT_FALSE(borrow ? hosq::detail::parse_value<NoJitReader>(actual, input.data(), input.size())
                        : hosq::detail::parse_value<NoJitReader>(actual, std::string_view(input)));
    EXPECT_EQ(actual, expected);
    actual.compact();
    EXPECT_EQ(actual, expected);
  }
}

}  // namespace
