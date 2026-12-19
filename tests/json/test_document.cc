#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "../support/cursor_values.hh"
#include "hosq/document.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/json/writer.hh"

namespace {

using namespace hosq;
using R = json::Reader<>;
using Strict = json::Reader<json::ParseOption().check_duplication(true)>;

struct Person {
  Field<"name", types::String> name;
};

TEST(Document, EscapedStringsAcrossBufferBoundaries) {
  for (auto n : {2043, 2044, 2048, 4095, 4096, 8193}) {
    Document<Person> doc;
    const std::string body(n, 'x');
    doc.assign(R"({"name":"\n)" + body + R"("})");
    ASSERT_FALSE(parse<R>(doc));
    EXPECT_EQ(*doc->name, "\n" + body);
    doc.assign(R"({"name":"\n)" + body + R"(\uD83D\uDE00\t"})");
    ASSERT_FALSE(parse<R>(doc));
    EXPECT_EQ(*doc->name, "\n" + body + "😀\t");
    doc.assign(R"({"name":"\n)" + body + R"(\uD800"})");
    EXPECT_TRUE(parse<R>(doc));
  }
}

TEST(Document, FileAndStreamPrepareBeforeReaderSelection) {
  Document<> d;
  EXPECT_EQ(parse<R>(d).code, ErrorCode::invalid_state);
  const std::filesystem::path dir(HOSQ_FIXTURE_DIR);
  ASSERT_FALSE(d.read(dir / "record.json"));
  EXPECT_FALSE(d);
  ASSERT_FALSE(parse<Strict>(d));
  EXPECT_EQ(d->view()["text"], "日本語");
  auto copy = std::make_shared<Document<>>(std::move(d));
  auto pinned = copy;
  d = {};
  std::istringstream stream(R"({"name":"a\nb"})");
  ASSERT_FALSE(d.read(stream));
  ASSERT_FALSE(parse<R>(d));
  EXPECT_EQ(d->view()["name"], "a\nb");
  EXPECT_EQ((*copy)->view()["text"], "日本語");
  EXPECT_EQ((*pinned)->view()["text"], "日本語");
  d.assign("null");
  EXPECT_TRUE(d.read(dir / "missing-file"));
  EXPECT_EQ(parse<R>(d).code, ErrorCode::invalid_state);
  EXPECT_FALSE(d);
}

TEST(Document, MoveKeepsPendingAndPublishedStorageAlive) {
  Document<> d;
  std::string source = R"({"first":"a\nb","second":"\uD83D\uDE00"})";
  source.reserve(source.size() + Document<>::padding_bytes);
  d.assign(std::move(source));
  static_assert(!std::is_copy_constructible_v<Document<>>);
  auto moved = std::move(d);
  // The moved-from document must report no pending input.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_EQ(parse<R>(d).code, ErrorCode::invalid_state);
  ASSERT_FALSE(parse<R>(moved));
  auto pinned = std::move(moved);
  moved = {};
  moved.assign("[]");
  ASSERT_FALSE(parse<R>(moved));
  EXPECT_EQ(pinned->view()["first"], "a\nb");
  EXPECT_EQ(pinned->view()["second"], "😀");
  EXPECT_EQ(pinned->view()["first"], "a\nb");
}

TEST(Document, TypedAndStrictPreserveDiagnostics) {
  Document<Person> person;
  std::string input = R"({"name":"ok"})";
  person.assign(input);
  input.clear();
  ASSERT_FALSE(parse<R>(person));
  for (std::string src : {R"({"name":"\uD800"})", R"({"name":123})", R"({"name":"x"}false)",
                          R"({"name":"a","\u006eame":"b"})"}) {
    struct {
      Field<"name", cursor_test::Text> name;
    } original;

    auto expected = hosq::detail::parse_value<Strict>(original, src);
    ASSERT_TRUE(expected);
    person.assign(src);
    auto actual = parse<Strict>(person);
    EXPECT_EQ(actual.code, expected.code);
    EXPECT_EQ(actual.offset, expected.offset);
    EXPECT_EQ(actual.detail, expected.detail);
    EXPECT_EQ(actual.path.size(), expected.path.size());
    EXPECT_FALSE(person);
  }
  Document<> doc;
  doc.assign(R"({"x":1,"\u0078":2})");
  EXPECT_EQ(parse<Strict>(doc).code, ErrorCode::duplicate_member);
  doc.assign(R"({"x":1,"\u0078":2})");
  EXPECT_FALSE(parse<R>(doc));
}

TEST(Document, LogicalEndIsIndependentOfZeroPadding) {
  for (std::size_t n : {15, 16, 17, 63, 64, 65, 511, 512, 513, 65535, 65536, 65537, 1048577}) {
    std::string s = R"({"k":")" + std::string(n - 8, 'a') + R"("})";
    std::istringstream stream(s);
    Document<> d;
    ASSERT_FALSE(d.read(stream));
    ASSERT_FALSE(parse<R>(d)) << n;
    std::string result;
    ASSERT_FALSE(dump<json::Writer<>>(*d, result));
    EXPECT_EQ(result, s);
    for (const std::string& bad : {s.substr(0, n - 1), s + static_cast<char>(0), s + "x",
                                   s.substr(0, n - 2) + "\xF0\x9F\x98\"}"}) {
      Dom ref;
      auto expected = hosq::detail::parse_value<R>(ref, bad);
      ASSERT_TRUE(expected);
      d.assign(bad);
      auto error = parse<R>(d);
      EXPECT_EQ(error.code, expected.code) << n;
      EXPECT_EQ(error.offset, expected.offset) << n;
    }
  }
  Document<> d;
  std::istringstream empty;
  ASSERT_FALSE(d.read(empty));
  EXPECT_TRUE(parse<R>(d));
}

TEST(Document, StreamBoundariesAndFailure) {
  Document<> doc;
  for (auto n : {65535, 65536, 65537, 131072}) {
    std::istringstream stream(std::string(n - 2, ' ') + "[]");
    ASSERT_FALSE(doc.read(stream));
    EXPECT_FALSE(stream.fail());
    ASSERT_FALSE(parse<R>(doc));
  }
  std::istringstream bad("[]");
  bad.setstate(std::ios::badbit);
  doc.assign("{}");
  EXPECT_TRUE(doc.read(bad));
  EXPECT_TRUE(doc);
}

TEST(Document, PreparedInputSupportsBorrowedTypedFields) {
  using Text = Elem<scan::scalar | decode::string_view | store::assign, encode::value>;

  struct View {
    Field<"name", Text> name;
  };

  Document<View> doc;
  doc.assign(std::string(R"({"name":"Ada"})"));
  ASSERT_FALSE(parse<R>(doc));
  auto handle = std::move(doc);
  doc = {};
  EXPECT_EQ(*handle->name, "Ada");
}

TEST(Document, IndexedWindowBoundaries) {
  Document<> doc;
  for (auto boundary : {8192, 65536, 73728, 1048576}) {
    for (int split = 1; split <= 3; ++split) {
      // The index starts immediately after the opening brace.
      std::string input = R"({"k":")";
      input.resize(1 + boundary - split, 'a');
      const auto pos = input.size();
      input += "😀";
      input.resize(1 + boundary + 8192 - 1, 'b');
      input += R"(\nend"})";
      input.resize(std::max<std::size_t>(input.size(), 65540), ' ');
      doc.assign(input);
      ASSERT_FALSE(parse<Strict>(doc));
      auto expected = input.substr(6, input.find('\\') - 6) + "\nend";
      EXPECT_EQ(doc->view()["k"], expected);
      input[pos + split] = 'x';
      Dom reference;
      auto error = hosq::detail::parse_value<Strict>(reference, input);
      ASSERT_TRUE(error);
      doc.assign(input);
      auto actual = parse<Strict>(doc);
      EXPECT_EQ(actual.code, error.code);
      EXPECT_EQ(actual.offset, error.offset);
      EXPECT_FALSE(doc);
    }
  }
}

TEST(Document, ReplacePendingInputAndReadEmptyStream) {
  Document<> doc;
  doc.assign(std::string(100000, 'x'));
  doc.assign("[1]");
  ASSERT_FALSE(parse<R>(doc));
  doc.assign("[]");
  std::istringstream empty;
  ASSERT_FALSE(doc.read(empty));
  EXPECT_TRUE(parse<R>(doc));
  EXPECT_FALSE(doc);
}

}  // namespace
