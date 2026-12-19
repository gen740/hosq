#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "hosq/detail/document_storage.hh"
#include "hosq/document.hh"
#include "hosq/format/bson/reader.hh"
#include "hosq/format/bson/writer.hh"
#include "hosq/format/cbor/reader.hh"
#include "hosq/format/cbor/writer.hh"
#include "hosq/format/flexbuffers/reader.hh"
#include "hosq/format/flexbuffers/writer.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/json/writer.hh"
#include "hosq/format/msgpack/reader.hh"
#include "hosq/format/msgpack/writer.hh"
#include "hosq/format/toml/reader.hh"
#include "hosq/format/toml/writer.hh"
#include "hosq/format/yaml/reader.hh"
#include "hosq/format/yaml/writer.hh"

namespace {

using namespace hosq;
namespace t = hosq::types;
using R = json::Reader<>;
static_assert(std::same_as<t::String::storage_type, std::string_view>);
static_assert(std::same_as<t::Array<t::Float64>::storage_type, std::span<const double>>);
static_assert(std::same_as<t::Array<t::Bool>::storage_type, std::span<const bool>>);

struct Payload {
  Field<"name", t::String> name;
  Field<"labels", t::Array<t::String>> labels;
  Field<"ids", t::Array<t::Int64>> ids;
};

template <class Reader, class Writer>
void round_trip() {
  Payload src;
  std::array<std::string_view, 2> labels{"x", "\t雪"};
  std::array<std::int64_t, 3> ids{5, 7, 8};
  *src.labels = labels;
  *src.ids = ids;
  *src.name = "a\nb";
  std::string wire;
  ASSERT_FALSE(dump<Writer>(src, wire));
  Document<Payload> d;
  d.assign(wire);
  auto e = parse<Reader>(d);
  ASSERT_FALSE(e) << e.detail << " " << e.offset;
  auto handle = std::move(d);
  d = {};
  EXPECT_EQ(*handle->name, "a\nb");
  ASSERT_EQ(handle->labels->size(), 2u);
  EXPECT_EQ((*handle->labels)[1], "\t雪");
  ASSERT_EQ(handle->ids->size(), 3u);
  EXPECT_EQ((*handle->ids)[2], 8);
  std::string out;
  ASSERT_FALSE(dump<Writer>(*handle, out));
  EXPECT_EQ(out, wire);
}

TEST(DocumentViews, ArenaRewindsAfterCleanupAndKeepsEarlierBlocksStable) {
  struct alignas(128) Aligned {
    std::uint64_t id;
  };

  struct Counted {
    int* live;

    explicit Counted(int& count) : live(&count) { ++*live; }

    Counted(const Counted& other) : Counted(*other.live) {}

    Counted(Counted&& other) noexcept : Counted(*other.live) {}

    auto operator=(const Counted&) -> Counted& = delete;
    auto operator=(Counted&&) -> Counted& = delete;

    ~Counted() { --*live; }
  };

  int live = 0;
  detail::DocumentStorage storage;
  for (std::size_t count : {32, 32, 4096, 1, 8192}) {
    auto* first = storage.slots<Aligned>(1);
    ASSERT_EQ(std::bit_cast<std::uintptr_t>(first) % alignof(Aligned), 0u);
    std::construct_at(first, Aligned{42});
    auto& items = storage.make_array<Counted>(2);
    for (std::size_t i = 0; i < count; ++i) items.emplace_back(live);
    EXPECT_EQ(live, static_cast<int>(count));
    EXPECT_EQ(first->id, 42u);
    storage.discard_decoded();
    EXPECT_EQ(live, 0);
  }
}

TEST(DocumentViews, DedicatedArenaBlocksPreserveTheSmallerTail) {
  alignas(64) std::array<std::byte, 128> local{};
  detail::DocumentStorage storage(local);
  for (int pass = 0; pass < 3; ++pass) {
    auto* first = storage.slots<std::uint64_t>(1);
    std::construct_at(first, 73u);
    auto* large = storage.slots<std::uint64_t>(65536);
    std::construct_at(large + 65535, 96u);
    auto* tail = storage.resource()->allocate(64, 64);
    EXPECT_EQ(tail, local.data() + 64);
    EXPECT_EQ(*first, 73u);
    EXPECT_EQ(large[65535], 96u);
    storage.discard_decoded();
  }
}

TEST(DocumentViews, YamlEscapesSurviveMovesAndAReadAfterFailure) {
  struct Words {
    Field<"words", t::Array<t::String>> words;
  };

  Document<Words> doc;
  const std::string word(4096, 'x');
  const auto input = R"(words: ["hello\nworld", ")" + word + R"(\t!"])";
  doc.assign(input);
  ASSERT_FALSE(parse<yaml::Reader<>>(doc));
  auto moved = std::move(doc);
  EXPECT_EQ(moved->words->front(), "hello\nworld");
  EXPECT_EQ(moved->words->back(), word + "\t!");
  moved.reset();
  moved.assign(R"(words: ["bad\q"])");
  ASSERT_TRUE(parse<yaml::Reader<>>(moved));
  EXPECT_FALSE(moved);
  moved.assign(input);
  ASSERT_FALSE(parse<yaml::Reader<>>(moved));
  EXPECT_EQ(moved->words->back(), word + "\t!");
}

TEST(DocumentViews, MappingCapacityFollowsTheDocumentAndNotCopiesOrMovedOutFields) {
  using Map = t::Mapping<t::String, t::String>;

  struct Messages {
    Field<"primary", Map> primary;
    Field<"secondary", Map> secondary;
  };

  Document<Messages> doc;
  doc.assign(R"({"primary":{"a":"first","b":"second"},"secondary":{"a":"other"}})");
  ASSERT_FALSE(parse<R>(doc));
  const auto* first = doc->primary.entries().data();
  const auto* second = doc->secondary.entries().data();
  ASSERT_NE(first, second);
  auto owner = std::move(doc);
  owner.reset();
  owner.assign(R"({"secondary":{"new":"right"},"primary":{"new":"left"}})");
  ASSERT_FALSE(parse<R>(owner));
  EXPECT_EQ(owner->primary.entries().data(), first);
  EXPECT_EQ(owner->secondary.entries().data(), second);
  ASSERT_EQ(owner->primary.size(), 1U);
  EXPECT_EQ(owner->primary.entries().front().second, "left");
  EXPECT_EQ(owner->secondary.entries().front().second, "right");

  // The vectors can outlive the document. Do not dereference their views
  // after the document releases its input.
  auto copy = *owner->secondary;
  auto taken = std::move(*owner->primary);
  owner.reset();
  owner.assign(R"({"primary":{},"secondary":{"x":"y"}})");
  ASSERT_FALSE(parse<R>(owner));
  EXPECT_TRUE(owner->primary.empty());
  EXPECT_EQ(owner->secondary.entries().data(), second);
  owner = {};
  EXPECT_EQ(taken.entries().data(), first);
  EXPECT_EQ(taken.size(), 1U);
  EXPECT_EQ(copy.size(), 1U);
}

TEST(DocumentViews, MappingResetPreservesDestructorOrderAndDefaultValues) {
  using Map = t::Mapping<t::String, t::String>;
  using TextMap = Map::storage_type;
  static unsigned observed;
  observed = 0;

  // Keep the schema an aggregate so only its destructor is user-provided.
  // NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
  struct Messages {
    Field<"items", Map> items;
    Default<"extras", Map> extras{[]() -> TextMap {
      TextMap map;
      map.emplace_back("default", "value");
      return map;
    }()};

    ~Messages() {
      if (!items.empty() && items.entries().front().second == "ok") ++observed;
    }
  };

  Document<Messages> doc;
  for (int i = 0; i < 3; ++i) {
    doc.assign(R"({"items":{"key":"ok"}})");
    ASSERT_FALSE(parse<R>(doc));
    ASSERT_EQ(doc->extras.size(), 1U);
    EXPECT_EQ(doc->extras.entries().front().first, "default");
    doc.reset();
    EXPECT_EQ(observed, static_cast<unsigned>(i + 1));
    doc.assign(R"({"items":{"broken":false}})");
    EXPECT_TRUE(parse<R>(doc));
    EXPECT_FALSE(doc);
  }
}

TEST(DocumentViews, YamlTextMappingPreservesEscapesAndFallback) {
  struct Labels {
    Field<"labels", t::Mapping<t::String, t::String>> labels;
  };

  Document<Labels> doc;
  doc.assign(R"(labels: {first: "hello\nworld", first: second})");
  ASSERT_FALSE(parse<yaml::Reader<>>(doc));
  const auto& entries = doc->labels->entries();
  ASSERT_EQ(entries.size(), 2u);
  EXPECT_EQ(entries[0].first, "first");
  EXPECT_EQ(entries[0].second, "hello\nworld");
  EXPECT_EQ(entries[1].first, entries[0].first);
  EXPECT_EQ(entries[1].second, "second");
  doc.reset();
  doc.assign("labels: {first: example, next: [nested]}");
  EXPECT_TRUE(parse<yaml::Reader<>>(doc));
  EXPECT_FALSE(doc);
}

TEST(DocumentViews, JsonNumberSpansValidateAllItemsBeforePublication) {
  struct Readings {
    Field<"samples", t::Array<t::Int32>> samples;
  };

  Document<Readings> doc;
  auto read = [&](const std::string& body) -> Error {
    doc.reset();
    doc.assign("{\"samples\":[" + body + "]}");
    return parse<json::Reader<>>(doc);
  };
  for (const auto count : {1, 9, 2048, 18000}) {
    std::string prefix;
    for (int i = 1; i < count; ++i) prefix += "7,";
    ASSERT_FALSE(read(prefix + " -23 "));
    ASSERT_EQ(doc->samples->size(), static_cast<std::size_t>(count));
    EXPECT_EQ(doc->samples->back(), -23);
    for (const auto* tail : {",1", "1,", "01", "2147483648", "2.5", "2] 0"}) {
      EXPECT_TRUE(read(prefix + tail)) << tail;
      EXPECT_FALSE(doc);
    }
  }
}

TEST(DocumentViews, BinarySpansAndPlainTextUseDocumentStorage) {
  auto check = []<class Reader, class Writer>() -> void {
    Payload src;
    const std::string text(768, 'q');
    const std::array<std::string_view, 2> labels = {"one", "two"};
    const std::array<std::int64_t, 3> ids = {1, -2, 3};
    *src.name = text;
    *src.labels = labels;
    *src.ids = ids;
    std::string wire;
    ASSERT_FALSE(dump<Writer>(src, wire));
    Document<Payload> doc;
    doc.assign(wire);
    ASSERT_FALSE(parse<Reader>(doc));
    ASSERT_EQ(doc->ids->size(), 3u);
    auto moved = std::move(doc);
    EXPECT_EQ((*moved->ids)[1], -2);
    EXPECT_EQ(*moved->name, text);
    moved.reset();
    moved.assign(wire);
    ASSERT_FALSE(parse<Reader>(moved));
    wire.assign(wire.size(), '#');
    EXPECT_EQ(*moved->name, text);
    EXPECT_EQ((*moved->labels)[0], "one");
    EXPECT_EQ((*moved->ids)[2], 3);
  };
  check.template operator()<msgpack::Reader<>, msgpack::Writer<>>();
  check.template operator()<cbor::Reader<>, cbor::Writer<>>();
}

TEST(DocumentViews, BinaryArrayLengthsAndTruncation) {
  auto check = []<class Reader, class Writer>() -> void {
    std::array<std::int64_t, 257> numbers{};
    for (std::size_t i = 0; i < numbers.size(); ++i) numbers[i] = static_cast<std::int64_t>(i);
    Document<Payload> doc;
    for (std::size_t n : {0, 1, 15, 16, 64, 257}) {
      Payload src;
      *src.name = "plain";
      *src.labels = {};
      *src.ids = std::span(numbers).first(n);
      std::string wire;
      ASSERT_FALSE(dump<Writer>(src, wire));
      doc.assign(wire);
      ASSERT_FALSE(parse<Reader>(doc));
      ASSERT_EQ(doc->ids->size(), n);
      if (n) EXPECT_EQ(doc->ids->back(), static_cast<std::int64_t>(n - 1));
      wire.pop_back();
      doc.assign(wire);
      EXPECT_TRUE(parse<Reader>(doc));
      EXPECT_FALSE(doc);
    }
  };
  check.template operator()<msgpack::Reader<>, msgpack::Writer<>>();
  check.template operator()<cbor::Reader<>, cbor::Writer<>>();
}

TEST(DocumentViews, TomlReorderedPlainAndEscapedFields) {
  Document<Payload> doc;
  doc.assign(R"(ids = [1, 2]
labels = ["first", "a\tb", "雪"]
name = "x\ny"
)");
  ASSERT_FALSE(parse<toml::Reader<>>(doc));
  EXPECT_EQ(*doc->name, "x\ny");
  ASSERT_EQ(doc->labels->size(), 3u);
  EXPECT_EQ((*doc->labels)[1], "a\tb");
  EXPECT_EQ((*doc->labels)[2], "雪");
  doc.assign("name = \"bad\xff\"\nlabels=[]\nids=[]\n");
  EXPECT_TRUE(parse<toml::Reader<>>(doc));
  EXPECT_FALSE(doc);
}

TEST(DocumentViews, ShortEscapesAndUnicodeAcrossBlockBoundaries) {
  struct Text {
    Field<"text", t::String> text;
  };

  for (std::size_t split = 0; split < 33; ++split) {
    SCOPED_TRACE(split);
    std::string body = R"(\n)" + std::string(split, 'a');
    std::string expected = "\n" + std::string(split, 'a');
    for (int i = 0; i < 12; ++i) {
      body += R"(\\\"雪\b\f\r\t\n\\u)";
      expected += "\\\"雪\b\f\r\t\n\\u";
    }
    body += std::string(544, 'z');
    expected += std::string(544, 'z');
    Document<Text> typed;
    Document<> dom;
    auto check = [&]<class Reader>(const std::string& input, const std::string& value) -> void {
      typed.assign(input);
      ASSERT_FALSE(parse<Reader>(typed));
      EXPECT_EQ(*typed->text, value);
      dom.assign(input);
      ASSERT_FALSE(parse<Reader>(dom));
      EXPECT_EQ(dom.view()["text"], value);
    };
    check.operator()<toml::Reader<>>("text = \"" + body + "\"", expected);
    check.operator()<R>(R"({"text":")" + body + R"(\uD83D\uDE00"})", expected + "😀");
    check.operator()<R>(R"({"text":"\t)" + std::string(split, 'x') + R"(\u0000)" + body + R"("})",
                        "\t" + std::string(split, 'x') + '\0' + expected);
  }
}

TEST(DocumentViews, TomlSpeculationPreservesInputForReplay) {
  Document<Payload> doc;
  // The literal string forces a restart after two pending basic strings.
  doc.assign(R"(name = "a\nb"
labels = ["a\"b", 'literal']
ids = [1, 2, 3,]
)");
  ASSERT_FALSE(parse<toml::Reader<>>(doc));
  EXPECT_EQ(*doc->name, "a\nb");
  ASSERT_EQ(doc->labels->size(), 2u);
  EXPECT_EQ(doc->labels->front(), "a\"b");
  EXPECT_EQ(doc->labels->back(), "literal");
  EXPECT_EQ(doc->ids->size(), 3u);

  // A closing bracket in a comment is only a hint for the reservation.
  doc.assign(R"(name = "a\nb"
labels = ["a\tb"]
ids = [1,2,3,4,5,6,7,8,9, # ]
       10,11,12,13,14,15,16,17,18,]
)");
  ASSERT_FALSE(parse<toml::Reader<>>(doc));
  ASSERT_EQ(doc->ids->size(), 18u);
  EXPECT_EQ(doc->ids->back(), 18);
  EXPECT_EQ(*doc->name, "a\nb");

  for (const char* bad : {"[1 2]", "[1,,2]", "[1,2 3]", "[1,2,3,4,5,6,7,8 9]", "[1,2,"}) {
    doc.assign("name = \"a\\nb\"\nlabels = [\"x\\ty\"]\nids = " + std::string(bad));
    EXPECT_TRUE(parse<toml::Reader<>>(doc)) << bad;
    EXPECT_FALSE(doc);
  }
}

TEST(DocumentViews, NumberSpansKeepEverySiblingAcrossPrefixSpills) {
  struct Matrix {
    Field<"rows", t::Array<t::Array<t::Float64>>> rows;
  };

  std::string rows = "[";
  for (int n = 0; n <= 40; ++n) {
    if (n) rows += ',';
    rows += '[';
    for (int i = 0; i < n; ++i) {
      if (i) rows += ',';
      rows += std::to_string(n * 100 + i) + ".5";
    }
    rows += ']';
  }
  rows += ']';
  auto check = [&]<class Reader>(const std::string& input) -> void {
    Document<Matrix> doc;
    doc.assign(input);
    ASSERT_FALSE(parse<Reader>(doc));
    auto moved = std::move(doc);
    ASSERT_EQ(moved->rows->size(), 41u);
    for (std::size_t n = 0; n <= 40; ++n) {
      const auto row = (*moved->rows)[n];
      ASSERT_EQ(row.size(), n);
      for (std::size_t i = 0; i < n; ++i) EXPECT_EQ(row[i], static_cast<double>(n * 100 + i) + 0.5);
    }
  };
  check.operator()<toml::Reader<>>("rows = " + rows);
  check.operator()<R>(R"({"rows":)" + rows + "}");
}

TEST(DocumentViews, EscapedViewsSurviveMoveAndReencode) {
  round_trip<R, json::Writer<>>();
  round_trip<toml::Reader<>, toml::Writer<>>();
  round_trip<flexbuffers::Reader<>, flexbuffers::Writer<>>();
}

TEST(DocumentViews, NestedAndRetained) {
  Document<t::Array<t::Array<t::String>>> doc;
  doc.assign(R"([["plain","a\u0000b"],[],["\uD83D\uDE00"]])");
  ASSERT_FALSE(parse<R>(doc));
  auto keep = std::move(doc);
  decltype(doc) moved;
  moved.assign(R"([["\uD800"]])");
  EXPECT_TRUE(parse<R>(moved));
  EXPECT_FALSE(moved);
  moved.assign("[]");
  ASSERT_FALSE(parse<R>(moved));
  EXPECT_TRUE(moved->value().empty());
  EXPECT_EQ(keep->value()[0][1], std::string_view("a\0b", 3));
  EXPECT_EQ(keep->value()[2][0], "😀");
  Document<t::Array<t::Bool>> flags;
  flags.assign("[true,false]");
  ASSERT_FALSE(parse<R>(flags));
  EXPECT_TRUE(flags->value()[0]);
  EXPECT_FALSE(flags->value()[1]);
}

TEST(DocumentViews, RejectMissingOwner) {
  t::String s;
  EXPECT_EQ(hosq::detail::parse_value<R>(s, R"("hello")").code, ErrorCode::invalid_state);
  t::Array<t::Int32> a;
  EXPECT_EQ(hosq::detail::parse_value<R>(a, "[1]").code, ErrorCode::invalid_state);
}

TEST(DocumentViews, NumericPrefixAndMalformedInput) {
  struct Row {
    Field<"x", t::Array<t::Float64>> x;
    Field<"s", t::String> s;
  };

  using Item = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;
  Document<t::Array<Item>> doc;
  for (int n : {0, 1, 2, 3, 4, 5, 31, 32, 33, 100}) {
    std::string input = R"([{"s":"雪\n\uD83D\uDE00","x":[)";
    for (int i = 0; i < n; ++i) {
      if (i) input += ',';
      input += std::to_string(i);
    }
    input += "]}]";
    doc.assign(input);
    ASSERT_FALSE(parse<R>(doc)) << n;
    const auto& row = doc->value()[0];
    EXPECT_EQ(*row.s, "雪\n😀");
    ASSERT_EQ(row.x->size(), static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) EXPECT_EQ((*row.x)[i], i);
  }
  for (std::string s :
       {R"([{"x":[1,],"s":"a"}])", R"([{"s":"\q","x":[]}])", R"([{"s":"\uD800","x":[]}])",
        "[{\"s\":\"\xc0\x80\",\"x\":[]}]", R"([{"x":[],"s":"a","s":"b"}])"}) {
    doc.assign(s);
    EXPECT_TRUE(parse<R>(doc));
    EXPECT_FALSE(doc);
  }
}

struct ViewOutput {
  Field<"messages", t::Mapping<t::String, t::String>> messages;
  Field<"samples", t::Array<t::Float64>> samples;
};

struct ChildView {
  Field<"title", t::String> title;
  Field<"counter", t::Uint64> counter;
};

TEST(DocumentViews, QuotedMapEntriesPreserveBothEndsAndFollowingFields) {
  struct Table {
    Field<"labels", t::Mapping<t::String, t::String>> labels;
    Field<"active", t::Bool> active;
  } table;

  *table.active = true;

  using TrustedJson = json::Writer<json::WriterOptions{.check_utf8 = false}>;
  using TrustedToml = toml::Writer<toml::WriterOptions{.check_utf8 = false}>;
  auto check = [&]<class Checked, class Trusted>(const std::string& expected) -> void {
    std::string checked, trusted;
    ASSERT_FALSE(dump<Checked>(table, checked));
    ASSERT_FALSE(dump<Trusted>(table, trusted));
    EXPECT_EQ(checked, expected);
    EXPECT_EQ(trusted, expected);
  };
  for (std::size_t n = 1; n <= 33; ++n) {
    for (std::size_t pos = 0; pos < n; ++pos) {
      std::string key(n, 'x');
      key[pos] = '"';
      auto escaped = key;
      escaped.insert(pos, 1, '\\');
      table.labels->clear();
      table.labels->emplace_back(key, "変更を保存");
      table.labels->emplace_back("after", "é😀");
      check.operator()<json::Writer<>, TrustedJson>(
          R"({"labels":{")" + escaped + R"(":"変更を保存","after":"é😀"},"active":true})");
      check.operator()<toml::Writer<>, TrustedToml>(R"("labels" = {")" + escaped +
                                                    R"(" = "変更を保存", "after" = "é😀"})" +
                                                    "\n\"active\" = true\n");
    }
  }
}

TEST(DocumentViews, EscapedScalarPreservesSuffixAndRejectsInvalidUtf8) {
  ChildView input;
  *input.counter = 123456789;
  for (std::size_t n : {0u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 511u, 1024u}) {
    std::string text(n, '\0');
    std::string escaped;
    for (std::size_t i = 0; i < n; ++i) escaped += R"(\u0000)";
    *input.title = text;
    std::string out;
    ASSERT_FALSE(dump<json::Writer<>>(input, out));
    EXPECT_EQ(out, R"({"title":")" + escaped + R"(","counter":123456789})");
    out.clear();
    ASSERT_FALSE(dump<toml::Writer<>>(input, out));
    EXPECT_EQ(out, "\"title\" = \"" + escaped + "\"\n\"counter\" = 123456789\n");
    for (const auto* bytes : {"\x80", "\xc0\xaf", "\xe0\x80\x80", "\xed\xa0\x80", "\xf0\x80\x80\x80",
                              "\xf4\x90\x80\x80", "\xf0\x90\x80"}) {
      const auto invalid = text + bytes;
      *input.title = invalid;
      out.clear();
      EXPECT_EQ(dump<json::Writer<>>(input, out).code, ErrorCode::invalid_utf8);
      out.clear();
      EXPECT_EQ(dump<toml::Writer<>>(input, out).code, ErrorCode::invalid_utf8);
    }
  }
}

struct NestedView {
  Field<"flag", t::Bool> flag;
  Field<"child", Elem<scan::object | decode::to<ChildView> | store::assign, encode::value>> child;
  Field<"names", t::Array<t::String>> names;
};

template <class Reader, class Strict, class Trusted, class Shallow>
void check_nested_writer() {
  NestedView input;
  *input.flag = true;
  *input.child.title = "snow 雪";
  *input.child.counter = 4'294'967'296ULL;
  std::array<std::string_view, 12> names{};
  for (std::size_t size : {0, 7, 16, 24, 31, 32, 127, 974, 1024, 4040, 4096}) {
    std::string storage(size, 'k');
    storage += "\n\"雪!";
    names.back() = std::string_view(storage).substr(0, storage.size() - 1);
    for (std::size_t count : {0, 12}) {
      *input.names = std::span<const std::string_view>(names).first(count);
      std::string checked, trusted;
      ASSERT_FALSE(dump<Strict>(input, checked));
      ASSERT_FALSE(dump<Trusted>(input, trusted));
      EXPECT_EQ(checked, trusted);
      Document<NestedView> doc;
      doc.assign(checked);
      ASSERT_FALSE(parse<Reader>(doc));
      EXPECT_EQ(*doc->child.counter, *input.child.counter);
      EXPECT_EQ(*doc->child.title, *input.child.title);
      ASSERT_EQ(doc->names->size(), count);
      if (count) EXPECT_EQ(doc->names->back(), names.back());
    }
  }
  names.back() = "\xED\xA0\x80";
  std::string out;
  auto err = dump<Strict>(input, out);
  EXPECT_EQ(err.code, ErrorCode::invalid_utf8);
  EXPECT_EQ(err.path, (ErrorPath{PathSegment::field("names"), PathSegment::element(11)}));
  names.back() = "";
  EXPECT_EQ(dump<Shallow>(input, out).code, ErrorCode::depth_limit_exceeded);
}

TEST(DocumentViews, StagedWritersPreserveNestedFieldsAndReplayFailures) {
  check_nested_writer<yaml::Reader<>, yaml::Writer<>,
                      yaml::Writer<yaml::WriterOptions{.check_utf8 = false}>, yaml::Writer<1>>();
  check_nested_writer<bson::Reader<>, bson::Writer<>,
                      bson::Writer<bson::WriterOptions{.check_utf8 = false}>, bson::Writer<1>>();
  NestedView input;
  *input.child.counter = UINT64_MAX;
  std::string out;
  const auto e = dump<bson::Writer<>>(input, out);
  EXPECT_EQ(e.code, ErrorCode::out_of_range);
  EXPECT_EQ(e.path, (ErrorPath{PathSegment::field("child"), PathSegment::field("counter")}));
}

TEST(DocumentViews, TrustedEscapingPreservesMixedRuns) {
  struct Text {
    Field<"text", t::String> text;
  } input;

  for (int n : {31, 32, 33, 63, 64, 65, 511, 512, 513, 4096}) {
    std::string text(n, 'z');
    for (int i = 0; i < n; i += 11) text[i] = static_cast<char>(i % 32);
    text += "雪\\\"\n";
    *input.text = text;
    std::string checked, trusted;
    ASSERT_FALSE(dump<json::Writer<>>(input, checked));
    ASSERT_FALSE(dump<json::Writer<json::WriterOptions{.check_utf8 = false}>>(input, trusted));
    EXPECT_EQ(checked, trusted);
    ASSERT_FALSE(dump<toml::Writer<>>(input, checked));
    ASSERT_FALSE(dump<toml::Writer<toml::WriterOptions{.check_utf8 = false}>>(input, trusted));
    EXPECT_EQ(checked, trusted);
  }
}

struct WriterRow {
  Field<"label", t::String> label;
  Field<"points", t::Array<t::Int64>> points;
};

struct WriterRows {
  Field<"rows", t::Array<Elem<scan::object | decode::to<WriterRow> | store::assign, encode::value>>>
      rows;
};

template <class Reader, class Strict, class Trusted>
void check_row_views() {
  const std::array<std::int64_t, 3> numbers{-1, 0, 1234567890123};
  std::array<WriterRow, 33> rows{};
  std::string backing(4096, 'x');
  backing += "雪!";
  *rows[0].label = std::string_view(backing).substr(1, backing.size() - 2);
  *rows[3].points = numbers;
  *rows[8].label = "abc";
  WriterRows model;
  *model.rows = rows;
  for (unsigned n : {0, 15, 16, 31, 32, 63, 64, 65, 111, 112, 255, 256, 4095}) {
    std::string text(n, 'a');
    for (int i = 0; i < 32; ++i) text.push_back(static_cast<char>(i));
    text += "\\\"\x7f雪";
    text.append(96, '\\');
    *rows[32].label = text;
    std::string expected, actual;
    ASSERT_FALSE(dump<Strict>(model, expected));
    ASSERT_FALSE(dump<Trusted>(model, actual));
    ASSERT_EQ(expected, actual);
    Document<WriterRows> decoded;
    decoded.assign(actual);
    ASSERT_FALSE(parse<Reader>(decoded));
    ASSERT_EQ(decoded->rows->size(), rows.size());
    EXPECT_EQ(*decoded->rows->front().label, *rows.front().label);
    EXPECT_EQ(*decoded->rows->back().label, text);
    EXPECT_EQ((*decoded->rows)[3].points->back(), numbers.back());
  }
  *rows[32].label = "\xED\xA0\x80";
  std::string out;
  const auto error = dump<Strict>(model, out);
  EXPECT_EQ(error.code, ErrorCode::invalid_utf8);
  EXPECT_EQ(error.path, (ErrorPath{PathSegment::field("rows"), PathSegment::element(32),
                                   PathSegment::field("label")}));
}

TEST(DocumentViews, WriterBatchesPreserveRecordViewsAndFailurePath) {
  check_row_views<yaml::Reader<>, yaml::Writer<>,
                  yaml::Writer<yaml::WriterOptions{.check_utf8 = false}>>();
  check_row_views<bson::Reader<>, bson::Writer<>,
                  bson::Writer<bson::WriterOptions{.check_utf8 = false}>>();
  check_row_views<json::Reader<>, json::Writer<>,
                  json::Writer<json::WriterOptions{.check_utf8 = false}>>();
}

TEST(DocumentViews, SameFormatWriteCanGrowPastInputAndReuseTheDestination) {
  struct Numbers {
    Field<"values", t::Array<t::Int64>> values;
  };

  std::array<std::int64_t, 1025> ids{};
  const auto check = [&]<class Reader, class Writer>() -> void {
    Numbers initial;
    ids.fill(1);
    *initial.values = ids;
    std::string wire;
    ASSERT_FALSE(dump<Writer>(initial, wire));
    Document<Numbers> doc;
    doc.assign(wire);
    ASSERT_FALSE(parse<Reader>(doc));
    ids.fill(std::numeric_limits<std::int64_t>::min());
    ids.back() = std::numeric_limits<std::int64_t>::max();
    *doc->values = ids;
    std::string output;
    ASSERT_FALSE(dump<Writer>(doc, output));
    ASSERT_GT(output.size(), wire.size() * 2);
    Document<Numbers> decoded;
    decoded.assign(output);
    ASSERT_FALSE(parse<Reader>(decoded));
    ASSERT_EQ(decoded->values->size(), ids.size());
    EXPECT_TRUE(std::ranges::equal(*decoded->values, ids));
    *doc->values = std::span(ids).first(1);
    output.assign("prefix");
    std::string expected = output;
    ASSERT_FALSE(dump<Writer>(*doc, expected));
    ASSERT_FALSE(dump<Writer>(doc, output));
    EXPECT_EQ(output, expected);
  };
  check.template operator()<R, json::Writer<>>();
  check.template operator()<msgpack::Reader<>, msgpack::Writer<>>();
  check.template operator()<cbor::Reader<>, cbor::Writer<>>();
}

TEST(DocumentViews, RewritingAnEditedArrayPreservesWriterErrorsAndLimits) {
  struct Numbers {
    Field<"data", t::Array<t::Float64>> data;
  };

  std::array<double, 601> values{};
  Numbers original;
  *original.data = values;
  std::string wire;
  ASSERT_FALSE(dump<json::Writer<>>(original, wire));
  Document<Numbers> doc;
  doc.assign(wire);
  ASSERT_FALSE(parse<R>(doc));
  std::string bytes;
  using Limited = msgpack::Writer<64, 128>;
  EXPECT_EQ(dump<Limited>(doc, bytes).code, ErrorCode::output_too_large);
  bytes.clear();
  ASSERT_FALSE(dump<msgpack::Writer<>>(doc, bytes));
  doc.assign(bytes);
  ASSERT_FALSE(parse<msgpack::Reader<>>(doc));
  bytes.clear();
  EXPECT_EQ(dump<Limited>(doc, bytes).code, ErrorCode::output_too_large);
  doc.assign(wire);
  ASSERT_FALSE(parse<R>(doc));
  values.fill(std::numeric_limits<double>::max());
  values.back() = std::numeric_limits<double>::infinity();
  *doc->data = values;
  std::string output;
  const auto error = dump<json::Writer<>>(doc, output);
  ASSERT_TRUE(error);
  EXPECT_EQ(error.path, (ErrorPath{PathSegment::field("data"), PathSegment::element(600)}));
}

TEST(DocumentViews, TrustedJsonEscapesEachByteOfShortViews) {
  struct Model {
    Field<"text", t::String> text;
  } input;

  using Trusted = json::Writer<json::WriterOptions{.check_utf8 = false}>;
  for (std::size_t size = 1; size <= 65; ++size) {
    std::string backing(size + 2, 'x');
    *input.text = std::string_view(backing).substr(1, size);
    for (std::size_t i = 1; i <= size; ++i) {
      for (char c : {'x', '"', '\\', '\n', '\0', '\x7f'}) {
        backing[i] = c;
        std::string checked, trusted;
        ASSERT_FALSE(dump<json::Writer<>>(input, checked));
        ASSERT_FALSE(dump<Trusted>(input, trusted));
        ASSERT_EQ(checked, trusted) << size << " / " << i;
      }
      backing[i] = 'x';
    }
  }
}

TEST(DocumentViews, MappingWritesOnlyTheSelectedSlice) {
  std::string key = "label!";
  std::string value = "東京!";
  ViewOutput input;
  input.messages->emplace_back(std::string_view(key).substr(0, 5),
                               std::string_view(value).substr(0, 6));
  input.messages->emplace_back("empty", std::string_view{});
  auto check = [&]<class Reader, class W>() -> void {
    std::string out;
    ASSERT_FALSE(dump<W>(input, out));
    Document<ViewOutput> decoded;
    decoded.assign(out);
    ASSERT_FALSE(parse<Reader>(decoded));
    const auto& pairs = decoded->messages->entries();
    ASSERT_EQ(pairs.size(), 2u);
    EXPECT_EQ(pairs.front().first, "label");
    EXPECT_EQ(pairs.front().second, "東京");
    EXPECT_TRUE(pairs.back().second.empty());
  };
  check.template operator()<yaml::Reader<>, yaml::Writer<>>();
  check.template operator()<bson::Reader<>, bson::Writer<>>();
}

template <class Reader, class Writer>
void check_view_output() {
  ViewOutput input;
  const std::array samples{1.25, -3.75};
  *input.samples = samples;
  input.messages->emplace_back("long-key", std::string_view{});
  input.messages->emplace_back("snow", "雨\n\"");
  std::string wire;
  ASSERT_FALSE(dump<Writer>(input, wire));
  Document<ViewOutput> copy;
  copy.assign(wire);
  ASSERT_FALSE(parse<Reader>(copy));
  const auto& entries = copy->messages->entries();
  ASSERT_EQ(entries.size(), 2u);
  EXPECT_TRUE(entries[0].second.empty());
  EXPECT_EQ(entries[1].second, "雨\n\"");
  ASSERT_EQ(copy->samples->size(), 2u);
  EXPECT_EQ((*copy->samples)[1], -3.75);
  input.messages->emplace_back("another-key", "\xED\xA0\x80");
  EXPECT_TRUE(dump<Writer>(input, wire));
}

template <class Strict, class Trusted>
void check_writer_text_policy() {
  static_assert(Strict::options.check_utf8 && !Trusted::options.check_utf8);
  static_assert(Trusted::options.max_depth == Strict::options.max_depth);
  for (int n : {0, 64, 4096}) {
    std::string text(n, 'a');
    text += "雪\n\\\"";
    ViewOutput input;
    input.messages->emplace_back("名前", text);
    std::string a, b;
    ASSERT_FALSE(dump<Strict>(input, a));
    ASSERT_FALSE(dump<Trusted>(input, b));
    EXPECT_EQ(a, b);
    // Contract probe only. Never pass malformed text in trusted mode.
    text[n] = static_cast<char>(0xff);
    EXPECT_TRUE(dump<Strict>(input, a));
    EXPECT_FALSE(dump<Trusted>(input, b));
    EXPECT_NE(b.find(static_cast<char>(0xff)), std::string::npos);
    ViewOutput key;
    key.messages->emplace_back(std::string_view(text.data(), n + 1), "ok");
    EXPECT_TRUE(dump<Strict>(key, a));
    EXPECT_FALSE(dump<Trusted>(key, b));
  }
  // Exercise bulk string emission, including expansion next to SIMD boundaries.
  for (int n : {7, 15, 16, 31, 32, 63, 64, 4095, 4096}) {
    std::string text(n, 'x');
    text += "雪\n\"\\\t";
    text += static_cast<char>(0x7f);
    const std::array<std::string_view, 3> labels{"", text, "é"};
    Payload model;
    *model.labels = labels;
    *model.name = text;
    std::string normal, trusted;
    ASSERT_FALSE(dump<Strict>(model, normal));
    ASSERT_FALSE(dump<Trusted>(model, trusted));
    EXPECT_EQ(normal, trusted);
    text[n] = static_cast<char>(0xff);
    EXPECT_TRUE(dump<Strict>(model, normal));
    EXPECT_FALSE(dump<Trusted>(model, trusted));
  }
}

TEST(DocumentViews, WriterTextPolicyIsStaticAndOnlyAffectsValidation) {
  check_writer_text_policy<json::Writer<>, json::Writer<json::WriterOptions{.check_utf8 = false}>>();
  check_writer_text_policy<toml::Writer<>, toml::Writer<toml::WriterOptions{.check_utf8 = false}>>();
  check_writer_text_policy<yaml::Writer<>, yaml::Writer<yaml::WriterOptions{.check_utf8 = false}>>();
  check_writer_text_policy<msgpack::Writer<>,
                           msgpack::Writer<msgpack::WriterOptions{.check_utf8 = false}>>();
  check_writer_text_policy<cbor::Writer<>, cbor::Writer<cbor::WriterOptions{.check_utf8 = false}>>();
  check_writer_text_policy<bson::Writer<>, bson::Writer<bson::WriterOptions{.check_utf8 = false}>>();
  check_writer_text_policy<flexbuffers::Writer<>,
                           flexbuffers::Writer<flexbuffers::WriterOptions{.check_utf8 = false}>>();

  ViewOutput key;
  key.messages->emplace_back(std::string_view("a\0b", 3), "ok");
  std::string out;
  EXPECT_TRUE(dump<bson::Writer<bson::WriterOptions{.check_utf8 = false}>>(key, out));
  EXPECT_TRUE(dump<flexbuffers::Writer<flexbuffers::WriterOptions{.check_utf8 = false}>>(key, out));
  using Limited = msgpack::Writer<msgpack::WriterOptions{.check_utf8 = false}, 2>;
  EXPECT_TRUE(dump<Limited>(key, out));
}

TEST(DocumentViews, WritersPreserveViewMappingsAndValidateContents) {
  check_view_output<R, json::Writer<>>();
  check_view_output<msgpack::Reader<>, msgpack::Writer<>>();
  check_view_output<cbor::Reader<>, cbor::Writer<>>();
  check_view_output<toml::Reader<>, toml::Writer<>>();
}

template <class Writer>
void check_limited_span() {
  struct Values {
    Field<"n", t::Array<t::Int64>> n;
  };

  const std::array<std::int64_t, 32> items = []() -> std::array<std::int64_t, 32> {
    std::array<std::int64_t, 32> a{};
    a.fill(INT64_MAX);
    return a;
  }();
  Values input;
  *input.n = items;
  std::string out;
  const auto e = dump<Writer>(input, out);
  ASSERT_EQ(e.code, ErrorCode::output_too_large);
  ASSERT_EQ(e.path.size(), 2u);
  EXPECT_EQ(e.path[0].name, "n");
  EXPECT_EQ(e.path[1].index, 4u);
}

TEST(DocumentViews, LimitedArrayWritesKeepFailingElementIndex) {
  check_limited_span<bson::Writer<2, 64>>();
  check_limited_span<msgpack::Writer<2, 48>>();
  check_limited_span<cbor::Writer<2, 48>>();
}

TEST(DocumentViews, MappingAndPinnedInput) {
  using Map = t::Mapping<t::String, t::String>;
  Document<Map> doc;
  doc.assign(R"({"x":"value","\u0078":"two"})");
  ASSERT_FALSE(parse<R>(doc));
  auto pinned = std::move(doc);
  doc = {};
  ASSERT_EQ(pinned->value().entries().size(), 2u);
  EXPECT_EQ(pinned->value().entries()[1].first, "x");
  doc.assign(R"({"x":"value","\u0078":"two"})");
  using Strict = json::Reader<json::ParseOption().check_duplication(true)>;
  EXPECT_EQ(parse<Strict>(doc).code, ErrorCode::duplicate_member);
  EXPECT_EQ(pinned->value().entries()[0].second, "value");
}

TEST(DocumentViews, OptionalAndVariantRetainViewsAcrossFallback) {
  struct Choices {
    Optional<"labels", t::Array<t::String>> labels;
    Field<"values", t::Variant<t::Array<t::String>, t::Array<t::Int64>>> values;
  };

  Document<Choices> doc;
  doc.assign(R"({"labels":["one","a\nb"],"values":[12,13]})");
  ASSERT_FALSE(parse<R>(doc));
  auto saved = std::move(doc);
  doc = {};
  const auto& labels = *saved->labels;
  if (!labels) FAIL() << "missing labels";
  EXPECT_EQ((*labels)[1], "a\nb");
  EXPECT_EQ(std::get<1>(*saved->values)[1], 13);
  doc.assign(R"({"values":["new"]})");
  ASSERT_FALSE(parse<R>(doc));
  EXPECT_FALSE(*doc->labels);
  EXPECT_EQ(std::get<0>(*doc->values)[0], "new");
  EXPECT_EQ((*labels)[1], "a\nb");
}

TEST(DocumentViews, ArrayViewsSurviveDocumentMove) {
  Document<t::Array<t::String>> doc;
  std::string s(512, 'z');
  doc.assign("[\"" + s + R"(","ok"])");
  ASSERT_FALSE(parse<R>(doc));
  auto handle = std::move(doc);
  doc = {};
  EXPECT_EQ(handle->value()[0], s);
  EXPECT_EQ(handle->value()[1], "ok");
}

TEST(DocumentViews, ExplicitEmptyArrayReplacesDefault) {
  static constexpr std::array<std::int64_t, 1> fallback{9};

  struct Defaults {
    Default<"numbers", t::Array<t::Int64>> numbers{std::span<const std::int64_t>(fallback)};
    Field<"ok", t::Bool> ok;
  };

  Document<Defaults> doc;
  doc.assign(R"({"ok":true})");
  ASSERT_FALSE(parse<R>(doc));
  ASSERT_EQ(doc->numbers->size(), 1u);
  doc.assign(R"({"numbers":[],"ok":true})");
  ASSERT_FALSE(parse<R>(doc));
  EXPECT_TRUE(doc->numbers->empty());
}

TEST(DocumentViews, UnorderedKeysAfterPrefix) {
  struct Row {
    Field<"id", t::Int64> id;
    Field<"item", t::String> item;
    Field<"items", t::Array<t::Int64>> items;
  };

  Document<Row> doc;
  for (const char* wire :
       {R"({"id":4,"items" : [1,2],"item":"tea"})", R"({"items":[1,2],"item":"tea","id":4})",
        R"({"item":"tea","id":4,"it\u0065ms":[1,2]})"}) {
    doc.assign(wire);
    ASSERT_FALSE(parse<R>(doc)) << wire;
    EXPECT_EQ(*doc->id, 4);
    EXPECT_EQ(*doc->item, "tea");
    ASSERT_EQ(doc->items->size(), 2u);
    EXPECT_EQ(doc->items->back(), 2);
  }
  for (const char* wire : {R"({"id":4,"items":[],"id":3})", R"({"id":4,"items":[],"itemx":"x"})",
                           R"({"id":4,"items":[],"item" "x"})", R"({"id":4,"items":[],"ite)",
                           R"({"id":4,"items":[],"item")", R"({"id":4,"items":[],"item":})"}) {
    doc.assign(wire);
    EXPECT_TRUE(parse<R>(doc)) << wire;
    EXPECT_FALSE(doc);
  }
}

TEST(DocumentViews, NestedDecimalPairsAndFallback) {
  struct Geometry {
    Field<"points", t::Array<t::Array<t::Float64>>> points;
    Field<"tag", t::String> tag;
  };

  Document<Geometry> doc;
  doc.assign(
      R"({"points":[[-0.0,0.000001],[-179.123456,89.9],[12.1234567,1e-4],[1.25, 3.0,4.0],[],[2.0]],"tag":"enough bytes after the pairs"})");
  ASSERT_FALSE(parse<R>(doc));
  auto points = *doc->points;
  ASSERT_EQ(points.size(), 6u);
  ASSERT_EQ(points[0].size(), 2u);
  EXPECT_TRUE(std::signbit(points[0][0]));
  EXPECT_EQ(points[0][1], 0.000001);
  EXPECT_EQ(points[1][0], -179.123456);
  EXPECT_EQ(points[1][1], 89.9);
  EXPECT_EQ(points[2][0], 12.1234567);
  EXPECT_EQ(points[2][1], 1e-4);
  ASSERT_EQ(points[3].size(), 3u);
  EXPECT_EQ(points[3][2], 4.);
  EXPECT_TRUE(points[4].empty());
  EXPECT_EQ(points[5].size(), 1u);
  for (std::string bad : {"01.25,3.0", "1.,3.0", "0.0,-", "1.0,2.0,", "1.0,2.0x"}) {
    doc.assign("{\"points\":[[" + bad + R"(]],"tag":"enough bytes for two numbers"})");
    EXPECT_TRUE(parse<R>(doc)) << bad;
    EXPECT_FALSE(doc);
  }
}

TEST(DocumentViews, ReorderedNumberArraySpill) {
  struct Row {
    Field<"tag", t::String> tag;
    Field<"numbers", t::Array<t::Float64>> numbers;
  };

  using Item = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;
  Document<t::Array<Item>> doc;
  for (int n : {1, 31, 32, 33, 64, 65}) {
    std::string body = R"([{"numbers":[12345678.123456789)";
    for (int i = 1; i < n; ++i) body += ", \n-1234567.123456789";
    doc.assign(body + R"(],"tag":"ok"}])");
    ASSERT_FALSE(parse<R>(doc));
    const auto numbers = *doc->value().front().numbers;
    ASSERT_EQ(numbers.size(), static_cast<std::size_t>(n));
    EXPECT_EQ(numbers.front(), 12345678.123456789);
    if (n > 1) EXPECT_EQ(numbers.back(), -1234567.123456789);
    doc.assign(body + R"(,],"tag":"bad"}])");
    EXPECT_TRUE(parse<R>(doc));
  }
}

TEST(DocumentViews, ProjectedSignedIntegerWidths) {
  struct Row {
    Field<"tag", t::String> tag;
    Field<"numbers", t::Array<t::Int64>> numbers;
  };

  using Item = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;
  Document<t::Array<Item>> doc;
  for (int width = 7; width <= 18; ++width) {
    const std::string digits(width, '9');
    const std::string head = R"([{"numbers":[)";
    const std::string tail = R"(],"tag":"more than sixteen bytes"}])";
    doc.assign(head + digits + ",-" + digits + tail);
    ASSERT_FALSE(parse<R>(doc));
    auto values = *doc->value().front().numbers;
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values[0], std::stoll(digits));
    EXPECT_EQ(values[1], -std::stoll(digits));
    for (const auto& invalid : {"0" + digits, "-0" + digits, digits + "x", digits + ".5"}) {
      doc.assign(head + invalid + tail);
      EXPECT_TRUE(parse<R>(doc)) << invalid;
    }
  }
}

TEST(DocumentViews, ReorderedSpanBlocksKeepEarlierRowsAlive) {
  struct Row {
    Field<"left", t::Array<t::Int64>> left;
    Field<"right", t::Array<t::Int64>> right;
    Field<"samples", t::Array<t::Float64>> samples;
  };

  using Item = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;
  constexpr std::array lengths{0, 1, 7, 31, 32, 33, 65, 2};
  std::string wire = "[";
  for (int i = 0; i < 96; ++i) {
    if (i) wire += ',';
    auto values = [&](int sign) -> std::string {
      std::string s = "[";
      for (int j = 0; j < lengths[i % lengths.size()]; ++j) {
        if (j) s += ',';
        s += std::to_string(sign * (100 * i + j));
      }
      return s + "]";
    };
    const auto a = "\"left\":" + values(1);
    const auto b = "\"right\":" + values(-1);
    const auto c = "\"samples\":[" + std::to_string(i) + ".25]";
    wire += "{" + (i % 2 ? c + "," + b + "," + a : a + "," + b + "," + c) + "}";
  }
  wire += ']';
  Document<t::Array<Item>> doc;
  doc.assign(wire);
  ASSERT_FALSE(parse<R>(doc));
  auto pin = std::move(doc);
  doc = {};
  wire.replace(wire.rfind("95.25"), 5, "95e+");
  doc.assign(wire);
  EXPECT_TRUE(parse<R>(doc));
  EXPECT_FALSE(doc);
  doc = {};
  ASSERT_EQ(pin->value().size(), 96u);
  for (int i = 0; i < 96; ++i) {
    const auto& row = pin->value()[i];
    const auto n = static_cast<std::size_t>(lengths[i % lengths.size()]);
    ASSERT_EQ(row.left->size(), n);
    ASSERT_EQ(row.right->size(), n);
    for (std::size_t j = 0; j < n; ++j) {
      const int expected = 100 * i + static_cast<int>(j);
      EXPECT_EQ((*row.left)[j], expected);
      EXPECT_EQ((*row.right)[j], -expected);
    }
    ASSERT_EQ(row.samples->size(), 1u);
    EXPECT_EQ(row.samples->front(), i + 0.25);
  }
}

TEST(DocumentViews, TomlInlineRowsKeepScalarTypes) {
  struct Row {
    Field<"a", t::Float64> a;
    Field<"b", t::Int64> b;
    Field<"s", t::String> s;
  };

  using Item = Elem<scan::object | decode::to<Row> | store::assign, encode::value>;

  struct Rows {
    Field<"r", t::Array<Item>> r;
  };

  Document<Rows> doc;
  doc.assign(R"(r=[{a=1.25,b=-9223372036854775808,s="x\n"}])");
  ASSERT_FALSE(parse<toml::Reader<>>(doc));
  ASSERT_EQ(doc->r->size(), 1u);
  EXPECT_EQ(*doc->r->front().a, 1.25);
  EXPECT_EQ(*doc->r->front().b, INT64_MIN);
  EXPECT_EQ(*doc->r->front().s, "x\n");
  doc.assign(R"(r=[{a=1,b=0,s="x"}])");
  auto error = parse<toml::Reader<>>(doc);
  EXPECT_EQ(error.code, ErrorCode::type_mismatch);
  EXPECT_EQ(error.offset, 6u);
  EXPECT_FALSE(doc);
  for (auto input : {R"(r=[{a=1.0,b=9223372036854775808,s="x"}])", R"(r=[{a=1.0,b=0,b=1,s="x"}])"}) {
    doc.assign(input);
    EXPECT_TRUE(parse<toml::Reader<>>(doc));
    EXPECT_FALSE(doc);
  }
}

template <class Reader, class Writer>
void array_boundaries() {
  std::array<std::string_view, 17> labels;
  labels.fill("x\n雪");
  std::array<std::int64_t, 17> ids{};
  for (int i = 0; i < 17; ++i) ids[i] = i % 2 ? -i : 92233720368LL + i;
  for (unsigned n : {0u, 1u, 2u, 9u, 10u, 11u, 16u, 17u}) {
    Payload src;
    *src.name = "data";
    *src.labels = {labels.data(), n};
    *src.ids = {ids.data(), n};
    std::string wire;
    ASSERT_FALSE(dump<Writer>(src, wire));
    Document<Payload> doc;
    doc.assign(wire);
    ASSERT_FALSE(parse<Reader>(doc)) << n;
    auto moved = std::move(doc);
    if constexpr (std::same_as<Reader, bson::Reader<>>) {
      if (n) {
        auto pos =
            wire.find(std::string_view("\x02"
                                       "0\0",
                                       3));
        ASSERT_NE(pos, std::string::npos);
        wire[pos + 1] = '1';
        Document<Payload> invalid;
        invalid.assign(wire);
        EXPECT_TRUE(parse<Reader>(invalid));
        EXPECT_FALSE(invalid);
      }
    }
    wire.assign(wire.size(), '!');
    ASSERT_EQ(moved->labels->size(), n);
    ASSERT_EQ(moved->ids->size(), n);
    for (unsigned i = 0; i < n; ++i) {
      EXPECT_EQ((*moved->ids)[i], ids[i]);
      EXPECT_EQ((*moved->labels)[i], labels[i]);
    }
  }
}

TEST(DocumentViews, ShortArraysAndFallbackKeepDocumentStorage) {
  array_boundaries<bson::Reader<>, bson::Writer<>>();
  array_boundaries<yaml::Reader<>, yaml::Writer<>>();
}

TEST(DocumentViews, CopiedInputStaysWithMovedOutDom) {
  for (const std::size_t n : {32u, 256u, 4096u, 4097u, 65536u}) {
    const std::string original(n, 'a');
    const std::string wire = R"({"s":")" + original + R"(\nend"})";
    Dom detached;
    {
      Document<> doc;
      doc.assign(wire);
      ASSERT_FALSE(parse<R>(doc));
      detached = std::move(*doc);
      doc.reset();
      doc.assign(R"({"s":"replacement"})");
      ASSERT_FALSE(parse<R>(doc));
      EXPECT_EQ(doc.view()["s"], "replacement");
    }
    EXPECT_EQ(detached.view()["s"], original + "\nend");
    detached.compact();
    EXPECT_EQ(detached.view()["s"], original + "\nend");
  }
}

TEST(DocumentViews, ChildArraySpillAndLateFallback) {
  struct Item {
    Field<"s", t::String> s;
  };

  struct Row {
    Field<"items", t::Array<Item>> items;
    Field<"names", t::Array<t::String>> names;
  };

  struct Root {
    Field<"version", t::Int32> version;
    Field<"rows", t::Array<Row>> rows;
  };

  Document<Root> doc;
  auto check = [&]<class Reader>(const std::string& wire, std::size_t count) -> void {
    doc.reset();
    doc.assign(wire);
    auto err = parse<Reader>(doc);
    ASSERT_FALSE(err) << err.detail;
    ASSERT_EQ(doc->rows->size(), 1u);
    const auto& row = doc->rows->front();
    ASSERT_EQ(row.items->size(), count);
    ASSERT_EQ(row.names->size(), count);
    for (std::size_t i = 0; i < count; ++i) {
      EXPECT_EQ(*(*row.items)[i].s, "row\n" + std::to_string(i));
      EXPECT_EQ((*row.names)[i], "name\t" + std::to_string(i));
    }
  };
  std::string json_items, toml_items, names;
  for (std::size_t i = 0; i <= 18; ++i) {
    const auto json_rows = R"({"rows":[{"items":[)" + json_items + R"(],"names":[)" + names + "]}],";
    check.operator()<R>(json_rows + R"("version":1})", i);
    check.operator()<R>(json_rows + R"("vers\u0069on":1})", i);
    const auto toml_rows = "rows = [{items=[" + toml_items + "],names=[" + names + "]}]\n";
    check.operator()<toml::Reader<>>(toml_rows + "version = 1", i);
    check.operator()<toml::Reader<>>(toml_rows + "version = 0x01", i);
    const auto comma = i ? "," : "";
    const auto suffix = std::to_string(i) + "\"";
    json_items += std::string(comma) + R"({"s":"row\n)" + suffix + "}";
    toml_items += std::string(comma) + R"({s="row\n)" + suffix + "}";
    names += std::string(comma) + R"("name\t)" + suffix;
  }
}

TEST(DocumentViews, TomlIndexedRetryKeepsNodeReservationAndOriginalEscapes) {
  Document<> doc(256);
  for (auto suffix : {"[group]\nn = 1", "n = 0x01", "n = 1"}) {
    std::string wire = R"(names = ["a\nb","c\\d","\t"])"
                       "\n";
    wire += suffix;
    doc.reset();
    doc.assign(wire);
    ASSERT_FALSE(parse<toml::Reader<>>(doc));
    EXPECT_GE(doc->node_capacity(), 256u);
    EXPECT_EQ(doc.view()["names"][0], "a\nb");
    EXPECT_EQ(doc.view()["names"][1], "c\\d");
    EXPECT_EQ(doc.view()["names"][2], "\t");
  }
  doc.assign("n = 1\nn = 2");
  EXPECT_EQ(parse<toml::Reader<>>(doc).code, ErrorCode::duplicate_member);
  EXPECT_FALSE(doc);
}

TEST(DocumentViews, TomlWideTablesCheckKeysWithinEachScope) {
  using Reader = toml::Reader<>;
  Document<> doc;
  for (int count : {8, 9, 64, 85, 86, 257}) {
    SCOPED_TRACE(count);
    // Equal length and suffix force collisions in the small-table filter.
    std::string entries = R"(k1000x = {inner = ["a\nb", 2]})";
    for (int i = 1; i < count; ++i)
      entries += ", k" + std::to_string(1000 + i) + "x = " + std::to_string(i);
    const auto table = "{" + entries + "}";
    doc.reset();
    doc.assign("a = " + table + "\nb = " + table + "\nk1000x = 42");
    ASSERT_FALSE(parse<Reader>(doc));
    EXPECT_EQ(doc.view()["a"]["k1000x"]["inner"][0], "a\nb");
    EXPECT_EQ(doc.view()["b"]["k1001x"], 1);
    EXPECT_EQ(doc.view()["k1000x"], 42);

    doc.reset();
    doc.assign("a = {" + entries + R"(, "k1000x" = 0})");
    EXPECT_EQ(parse<Reader>(doc).code, ErrorCode::duplicate_member);
    EXPECT_FALSE(doc);
  }
}

TEST(DocumentViews, YamlPooledValuesSurviveReuseAndKeyChecks) {
  Document<> doc;
  auto check = [&]<class Reader>() -> void {
    std::string input = R"("key\t1": ["before", "a\nb", "c\\d", "after"]
block: |-
  first
  second
)";
    doc.reset();
    doc.assign(input);
    input.clear();
    ASSERT_FALSE(parse<Reader>(doc));
    EXPECT_EQ(doc.view()["key\t1"][1], "a\nb");
    EXPECT_EQ(doc.view()["key\t1"][2], "c\\d");
    doc->compact();
    EXPECT_EQ(doc.view()["key\t1"][3], "after");
    EXPECT_EQ(doc.view()["block"], "first\nsecond");
  };
  check.operator()<yaml::Reader<>>();
  using Strict = yaml::Reader<yaml::ParseOption().check_duplication(true)>;
  check.operator()<Strict>();
  doc.assign("\"key\\t1\": 1\n\"key\\x091\": 2");
  EXPECT_EQ(parse<Strict>(doc).code, ErrorCode::duplicate_member);
}

TEST(DocumentViews, YamlDirectDomCommitsEscapesAndFoldedScalarsInOrder) {
  using Reader = yaml::Reader<>;
  Document<> doc;
  for (std::size_t width = 0; width <= 32; ++width) {
    const std::string text(width, 'a');
    const auto input = std::string(R"("key\n": ["\t)") + text + R"(\\", [], {}, "\u263A", 'x''y']
empty: |-
folded: >-
  first
  second
end: "\0\a\b\t\n\v\f\r\e\ \"\/\\"
)";
    doc.assign(input);
    ASSERT_FALSE(parse<Reader>(doc));
    const auto values = doc.view()["key\n"];
    EXPECT_EQ(values[0], "\t" + text + "\\");
    EXPECT_EQ(values[3], "\xe2\x98\xba");
    EXPECT_EQ(values[4], "x'y");
    EXPECT_EQ(doc.view()["empty"], "");
    EXPECT_EQ(doc.view()["folded"], "first second");
    EXPECT_EQ(doc.view()["end"], std::string_view("\0\a\b\t\n\v\f\r\x1b \"/\\", 13));
    doc.reset();
  }
}

TEST(DocumentViews, YamlLateFallbackReadsOriginalEscapes) {
  using Reader = yaml::Reader<>;
  Document<> doc;
  const std::string prefix = R"(first: ["a\nb", "c\u0064"]
)";
  doc.assign(prefix + "ref: &x [1, 2]\ncopy: *x\n");
  ASSERT_FALSE(parse<Reader>(doc));
  EXPECT_EQ(doc.view()["first"][0], "a\nb");
  EXPECT_EQ(doc.view()["first"][1], "cd");
  EXPECT_EQ(doc.view()["copy"][1], 2);
  doc.reset();
  doc.assign(prefix + "pairs: [key: value]\n");
  ASSERT_FALSE(parse<Reader>(doc));
  EXPECT_EQ(doc.view()["first"][0], "a\nb");
  EXPECT_EQ(doc.view()["pairs"][0]["key"], "value");
  doc.reset();
  doc.assign(prefix + "---\ninvalid\n");
  const auto error = parse<Reader>(doc);
  EXPECT_EQ(error.code, ErrorCode::trailing_data);
  EXPECT_EQ(error.offset, prefix.size());
  EXPECT_FALSE(doc);
}

TEST(DocumentViews, FrameCheckpointsSurviveStackGrowth) {
  hosq::detail::GrowableFrames<unsigned> frames;
  for (unsigned i = 0; i < 4; ++i) frames.push_back(i);
  auto shallow = frames;
  for (unsigned i = 4; i < 19; ++i) frames.push_back(i);
  auto deep = frames;
  frames.clear();
  frames = shallow;
  EXPECT_EQ(frames.back(), 3u);
  frames = deep;
  deep.back() = 77;
  for (unsigned i = 19; i > 0; --i) {
    EXPECT_EQ(frames.back(), i - 1);
    frames.pop_back();
  }
  EXPECT_TRUE(frames.empty());
}

}  // namespace
