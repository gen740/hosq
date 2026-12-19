#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hosq/format/yaml/reader.hh"
#include "hosq/format/yaml/writer.hh"
#include "hosq/hosq.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;

struct YamlPayload {
  hosq::Field<"name", cursor_test::Text> name;
  hosq::Field<"count", types::Uint64> count;
  hosq::Field<"ratio", types::Float64> ratio;
  hosq::Field<"ok", types::Bool> ok;
  hosq::Field<"none", types::Null> none;
  hosq::Field<"values", cursor_test::List<types::Int64>> values;
};

struct YamlRecord {
  hosq::Field<"id", types::Uint64> id;
  hosq::Entry<hosq::Key<"payload">,
              Elem<scan::object | decode::to<YamlPayload> | store::assign, encode::value>>
      payload;
};

struct ProjectedRecord {
  Entry<Key<"id">,
        Elem<scan::scalar | decode::detail::number<std::uint64_t> | store::assign, noop_encoder>>
      id;
  Entry<Key<"name">, Elem<scan::scalar | decode::string_view | store::assign, noop_encoder>> name;
  Optional<"extra", Elem<decode::skip, noop_encoder>> extra;
  Optional<"ignored", Elem<decode::skip, noop_encoder>> ignored;
};

TEST(YamlReader, BlockMappingAndNestedSequence) {
  const std::string_view input = R"(---
# Leading comment
id: 42
payload:
  name: "hello\nworld"
  count: 0x20
  ratio: 3.5
  ok: true
  none: ~
  values:
    - -10
    - 0
    - 99
...
)";
  YamlRecord rec;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(rec, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*rec.id, 42U);
  EXPECT_EQ(*rec.payload->name, "hello\nworld");
  EXPECT_EQ(*rec.payload->count, 32U);
  EXPECT_DOUBLE_EQ(*rec.payload->ratio, 3.5);
  EXPECT_TRUE(*rec.payload->ok);
  EXPECT_EQ(*rec.payload->none, nullptr);
  EXPECT_EQ(*rec.payload->values, (std::vector<std::int64_t>{-10, 0, 99}));
}

TEST(YamlReader, FlowSyntaxAndQuotedStrings) {
  struct FlowDoc {
    hosq::Field<"single", cursor_test::Text> single;
    hosq::Field<"unicode", cursor_test::Text> unicode;
    hosq::Field<"nums", cursor_test::List<types::Int64>> nums;
    hosq::Field<"flag", types::Bool> flag;
  };

  const std::string_view input =
      R"({single: 'it''s fine', unicode: "\u3042\uD83D\uDE00", nums: [1, 0o10, -5], flag: False})";
  FlowDoc doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(doc, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.single, "it's fine");
  EXPECT_EQ(*doc.unicode, "\xE3\x81\x82\xF0\x9F\x98\x80");
  EXPECT_EQ(*doc.nums, (std::vector<std::int64_t>{1, 8, -5}));
  EXPECT_FALSE(*doc.flag);
}

TEST(YamlReader, FlowSeparatorsPreserveCollectionEndsAndEmptyValues) {
  constexpr std::string_view input =
      "items: [ {}, [], {x: ,}, # trailing comma\n"
      "  ]\n"
      "tail: 7\n";
  Document<> doc;
  doc.assign(input);
  ASSERT_FALSE(parse<yaml::Reader<>>(doc));
  const auto items = doc.view()["items"];
  ASSERT_EQ(items.size(), 3U);
  EXPECT_TRUE(items[0].is<DomKind::Object>());
  EXPECT_TRUE(items[1].is<DomKind::Array>());
  EXPECT_TRUE(items[2]["x"].is<DomKind::Null>());
  EXPECT_EQ(doc.view()["tail"], 7);

  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  reader.reset(state, input);
  std::string closes;
  while (reader.next_token(state)) {
    const auto token = reader.current_token(state);
    if (token.type == TokenType::End) break;
    if (token.type == TokenType::ArrayEnd || token.type == TokenType::ObjectEnd) {
      if (token.length == 0) {
        EXPECT_EQ(token.offset, input.size());
      } else {
        closes.append(input.substr(token.offset, token.length));
      }
    }
  }
  EXPECT_FALSE(state.failure);
  EXPECT_EQ(closes, "}]}]");
}

TEST(YamlReader, IndentlessSequenceRestoresSiblingAfterEmptyItem) {
  constexpr std::string_view input =
      "items: &list\n"
      "- {x: 1}\n"
      "- # empty last item\n"
      "again: *list\n"
      "tail: 2\n";
  Document<> doc;
  doc.assign(input);
  ASSERT_FALSE(parse<yaml::Reader<>>(doc));
  const auto root = doc.view();
  ASSERT_EQ(root["items"].size(), 2U);
  EXPECT_EQ(root["items"][0]["x"], 1);
  EXPECT_TRUE(root["items"][1].is<DomKind::Null>());
  EXPECT_EQ(root["again"], root["items"]);
  EXPECT_EQ(root["tail"], 2);
}

TEST(YamlReader, ShuffledTypedArraysPreserveNumericFallbacks) {
  struct Doc {
    hosq::Default<"label", cursor_test::Text> label{""};
    hosq::Field<"nums", cursor_test::List<types::Int64>> nums;
  };

  const std::string_view input = R"(
nums: [+01, -0, -999999999999999999, 9223372036854775807,
       -9223372036854775808, 0o10, !!int 19, &n 20, *n]
label: row
)";
  Doc doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(doc, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.label, "row");
  EXPECT_EQ(*doc.nums, (std::vector<std::int64_t>{
                           1, 0, -999999999999999999, std::numeric_limits<std::int64_t>::max(),
                           std::numeric_limits<std::int64_t>::min(), 8, 19, 20, 20}));

  Doc simple, empty, rejected;
  ASSERT_FALSE(
      hosq::detail::parse_value<yaml::Reader<>>(simple, "nums: [1 , +2, -3, 004 ]\nlabel: after\n"));
  EXPECT_EQ(*simple.label, "after");
  EXPECT_EQ(*simple.nums, (std::vector<std::int64_t>{1, 2, -3, 4}));
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(empty, "nums: []\n"));
  EXPECT_TRUE(empty.nums->empty());
  EXPECT_TRUE(
      hosq::detail::parse_value<yaml::Reader<>>(rejected, "nums: [1, 9223372036854775808]\n"));
}

TEST(YamlReader, ShuffledDocumentArraysResumeAfterTaggedValuesAndAliases) {
  struct Row {
    Field<"id", types::Int64> id;
    Field<"names", types::Array<types::String>> names;
    Field<"flag", types::Bool> flag;
  };

  struct Records {
    Field<"rows", types::Array<Row>> rows;
    Field<"tail", types::Int64> tail;
  };

  Document<Records> doc;
  doc.assign(R"(rows:
- names: [&name "a\nb", !!str 42, *name]
  flag: true
  id: 1
- flag: false
  names: ["", "second"]
  id: 2
tail: 3
)");
  ASSERT_FALSE(parse<yaml::Reader<>>(doc));
  ASSERT_EQ(doc->rows->size(), 2U);
  const auto& first = doc->rows->front();
  const auto& second = doc->rows->back();
  ASSERT_EQ(first.names->size(), 3U);
  EXPECT_EQ((*first.names)[0], "a\nb");
  EXPECT_EQ((*first.names)[1], "42");
  EXPECT_EQ((*first.names)[2], "a\nb");
  EXPECT_TRUE(*first.flag);
  ASSERT_EQ(second.names->size(), 2U);
  EXPECT_EQ((*second.names)[1], "second");
  EXPECT_FALSE(*second.flag);
  EXPECT_EQ(*second.id, 2);
  EXPECT_EQ(*doc->tail, 3);
}

TEST(YamlReader, CompactFlowPairsPreserveKeyBindings) {
  using Strings = cursor_test::Text;
  using Pair = types::Mapping<Strings, Strings>;
  cursor_test::List<Pair> pairs;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(
      pairs, R"([&k !!str false: *k, *k : again, "quoted":adjacent])");
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(pairs.value().size(), 3U);
  const std::vector<std::pair<std::string, std::string>> expected = {
      {"false", "false"}, {"false", "again"}, {"quoted", "adjacent"}};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(pairs.value()[i].size(), 1U);
    EXPECT_EQ(pairs.value()[i].entries().front(), expected[i]);
  }
  cursor_test::List<Strings> plain;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(plain, "[a:b, https://example.com]"));
  EXPECT_EQ(plain.value(), (std::vector<std::string>{"a:b", "https://example.com"}));
}

TEST(YamlReader, CompactCollectionKeysMatchBracedMappings) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type compact, braced;
  reader.reset(compact, "[&key [&a inner, *a]: *key, *a, : empty, ? lonely]");
  reader.reset(braced, "[{&key [&a inner, *a]: *key}, *a, {: empty}, {lonely:}]");
  ASSERT_FALSE(compact.failure) << compact.failure.detail;
  ASSERT_FALSE(braced.failure) << braced.failure.detail;
  for (;;) {
    ASSERT_TRUE(reader.next_token(compact));
    ASSERT_TRUE(reader.next_token(braced));
    ASSERT_EQ(compact.token.type, braced.token.type);
    ASSERT_EQ(compact.token.context, braced.token.context);
    if (braced.token.type == TokenType::Scalar) {
      EXPECT_EQ(reader.current_string(compact), reader.current_string(braced));
    }
    if (braced.token.type == TokenType::End) break;
  }
}

TEST(YamlReader, CompactFlowPairLimitsAndNestedKeys) {
  yaml::Reader<3> reader;
  yaml::Reader<3>::state_type state;
  auto error = [&](std::string_view input) -> auto {
    reader.reset(state, input);
    return state.failure.code;
  };
  EXPECT_EQ(error("[[&a 1, *a]: *a]"), ErrorCode::ok);
  EXPECT_EQ(error("[[[1]]: 2]"), ErrorCode::depth_limit_exceeded);
  EXPECT_EQ(error("[a\n: next]"), ErrorCode::unexpected_token);
  EXPECT_EQ(error("[&k a, *k :attached]"), ErrorCode::unexpected_token);
  std::string key;
  for (int i = 0; i < 1024; ++i) key += "é";
  EXPECT_EQ(error("[" + key + ": b]"), ErrorCode::ok);
  EXPECT_EQ(error("[" + key + "é: b]"), ErrorCode::invalid_token);
  EXPECT_EQ(error("[? " + key + "é : b]"), ErrorCode::ok);
}

TEST(YamlReader, ResolvesCoreTagsBeforeTypedDecode) {
  struct Doc {
    hosq::Field<"label", cursor_test::Text> label;
    hosq::Field<"alias", cursor_test::Text> alias;
    hosq::Field<"count", types::Int64> count;
    hosq::Field<"ratio", types::Float64> ratio;
    hosq::Field<"flag", types::Bool> flag;
    hosq::Field<"missing", types::Null> missing;
  };

  Doc doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(doc, R"(!!map
label: &label !!str false
alias: *label
count: !!int "\x34\x32"
ratio: !!float '2'
flag: !<tag:yaml.org,2002:bool> TRUE
missing: !!null
)");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.label, "false");
  EXPECT_EQ(*doc.alias, "false");
  EXPECT_EQ(*doc.count, 42);
  EXPECT_EQ(*doc.ratio, 2.0);
  EXPECT_TRUE(*doc.flag);
}

TEST(YamlReader, TapePreservesResolvedScalarsAndPooledAliasSpans) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  constexpr std::string_view input =
      R"([&i !!int "\x34\x32", &s "one\ntwo", *i, *s, !!float '-0.0', 0xffffffffffffffff])";
  reader.reset(state, input);
  ASSERT_FALSE(state.failure);
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.next_token(state));
  SemanticNumber number;
  ASSERT_TRUE(reader.read_semantic(state, number));
  EXPECT_EQ(std::get<std::int64_t>(number.value), 42);
  const Token int_span = state.token;
  ASSERT_TRUE(reader.next_token(state));
  std::string decoded;
  ASSERT_TRUE(reader.read_string(state, decoded));
  EXPECT_EQ(decoded, "one\ntwo");
  const Token str_span = state.token;
  const auto checkpoint = state.checkpoint();
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.read_semantic(state, number));
    EXPECT_EQ(std::get<std::int64_t>(number.value), 42);
    EXPECT_EQ(state.token.offset, int_span.offset);
    EXPECT_EQ(state.token.length, int_span.length);
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.read_string(state, decoded));
    EXPECT_EQ(decoded, "one\ntwo");
    EXPECT_EQ(state.token.offset, str_span.offset);
    EXPECT_EQ(state.token.length, str_span.length);
    if (i == 0) state.rollback(checkpoint);
  }
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.read_semantic(state, number));
  EXPECT_TRUE(std::signbit(std::get<double>(number.value)));
  ASSERT_TRUE(reader.next_token(state));
  ASSERT_TRUE(reader.read_semantic(state, number));
  EXPECT_EQ(std::get<std::uint64_t>(number.value), std::numeric_limits<std::uint64_t>::max());
}

TEST(YamlReader, LargePooledScalarsKeepTheirFullLengthAndFollowingAliases) {
  using Reader = yaml::Reader<>;
  constexpr std::size_t limit = std::numeric_limits<std::uint16_t>::max();
  for (const auto length : {limit - 1, limit, limit + 1, 2 * limit}) {
    const std::string text(length - 1, 'x');
    const auto input = "[&s \"" + text + R"(\n", &i !!int "\x34\x32", *s, *i, "a\tb"])";
    Reader reader;
    Reader::state_type state;
    reader.reset(state, input);
    ASSERT_FALSE(state.failure);
    ASSERT_TRUE(reader.next_token(state));
    std::string decoded;
    for (int i = 0; i < 2; ++i) {
      ASSERT_TRUE(reader.next_token(state));
      ASSERT_TRUE(reader.read_string(state, decoded));
      EXPECT_EQ(decoded, text + '\n');
      ASSERT_TRUE(reader.next_token(state));
      SemanticNumber number;
      ASSERT_TRUE(reader.read_semantic(state, number));
      EXPECT_EQ(std::get<std::int64_t>(number.value), 42);
    }
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.read_string(state, decoded));
    EXPECT_EQ(decoded, "a\tb");
  }
}

struct ReadTaggedInteger {
  template <class Context>
  auto operator()(int value, const Context& ctx) const -> std::pair<std::string, int> {
    return {std::string(ctx.reader_state().tag), value};
  }
};

TEST(YamlReader, PipelineCanReadOrIgnoreNonCoreTags) {
  using Tagged =
      Elem<scan::scalar | decode::detail::number<int> | step<ReadTaggedInteger> | store::assign,
           noop_encoder>;
  constexpr std::string_view input = "[&d !meter 3, *d, 4, !!int 5, !!units 6]";
  cursor_test::List<Tagged> tagged;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(tagged, input));
  EXPECT_EQ(tagged.value(),
            (std::vector<std::pair<std::string, int>>{{"!meter", 3},
                                                      {"!meter", 3},
                                                      {"", 4},
                                                      {"tag:yaml.org,2002:int", 5},
                                                      {"tag:yaml.org,2002:units", 6}}));
  cursor_test::List<types::Int<int>> plain;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(plain, input));
  EXPECT_EQ(plain.value(), (std::vector<int>{3, 3, 4, 5, 6}));
}

TEST(YamlReader, PipelineReceivesExpandedTagsFromDocumentHandles) {
  using Tagged =
      Elem<scan::scalar | decode::detail::number<int> | step<ReadTaggedInteger> | store::assign,
           noop_encoder>;
  cursor_test::List<Tagged> items;
  const auto err =
      hosq::detail::parse_value<yaml::Reader<>>(items,
                                                "%YAML 1.2\r\n"
                                                "%TAG !u! urn:units: # Named handle\r\n"
                                                "%TAG ! !app-\r\n"
                                                "%TAG !! urn:custom:\r\n"
                                                "%TAG !core! tag:yaml.org,2002:\r\n"
                                                "--- [&m !u!m%2Fs 3, *m, !speed 4, !!str 5, "
                                                "!core!int '6', !<urn:units:m%2Fs> 7, !u!m%21 8, "
                                                "!<urn:units:m%21> 9]");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(items.value(), (std::vector<std::pair<std::string, int>>{{"urn:units:m%2Fs", 3},
                                                                     {"urn:units:m%2Fs", 3},
                                                                     {"!app-speed", 4},
                                                                     {"urn:custom:str", 5},
                                                                     {"tag:yaml.org,2002:int", 6},
                                                                     {"urn:units:m%2Fs", 7},
                                                                     {"urn:units:m!", 8},
                                                                     {"urn:units:m%21", 9}}));
}

TEST(YamlReader, DecodesOneTypedValuePerStreamDocument) {
  using Reader = yaml::Reader<>;
  Reader reader;
  Reader::state_type state;
  constexpr std::string_view input = "# preamble\r\n...\r\n--- &value [1, *missing]\r\n";
  reader.reset_stream(state, input);
  EXPECT_FALSE(reader.next_document(state));
  EXPECT_EQ(state.failure.offset, input.find("*missing"));
  EXPECT_FALSE(reader.next_document(state));

  reader.reset_stream(state, "--- &value 10\r\n... # end\r\n...\r\n20\r\n--- &value 30\r\n");
  std::vector<int> values;
  while (reader.next_document(state)) {
    types::Int<int> value;
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_FALSE(hosq::detail::Decoder<Reader>::decode_nested(value, reader, state));
    values.push_back(value.value());
    ASSERT_TRUE(reader.next_token(state));
    EXPECT_EQ(state.token.type, TokenType::End);
  }
  EXPECT_FALSE(reader.error(state));
  EXPECT_EQ(values, (std::vector<int>{10, 20, 30}));
  EXPECT_FALSE(reader.next_document(state));
}

TEST(YamlReader, SeparatesStreamEndFromExplicitNullDocuments) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  for (const auto input : {"", "# comment\n", "...\n", "# comment\n...\n... # end"}) {
    reader.reset_stream(state, input);
    EXPECT_FALSE(reader.next_document(state)) << input;
    EXPECT_FALSE(reader.error(state)) << input;
    reader.reset(state, input);
    EXPECT_EQ(state.failure.code, ErrorCode::unexpected_eof) << input;
  }
  reader.reset_stream(state, "---\n---\n");
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(reader.next_document(state));
    ASSERT_TRUE(reader.next_token(state));
    EXPECT_EQ(state.token.context, static_cast<std::uint8_t>(detail::NativeContext::null));
  }
  EXPECT_FALSE(reader.next_document(state));
  EXPECT_FALSE(reader.error(state));
  reader.reset(state, "---\n---\n");
  EXPECT_EQ(state.failure.code, ErrorCode::trailing_data);
}

TEST(YamlReader, StreamBindingsAndErrorsAreDocumentScoped) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  for (std::string_view input : {"--- &a 1\n--- *a", "%TAG !x! urn:one:\n--- !x!m 1\n--- !x!m 2"}) {
    reader.reset_stream(state, input);
    ASSERT_TRUE(reader.next_document(state));
    EXPECT_FALSE(reader.next_document(state));
    EXPECT_EQ(state.failure.code, ErrorCode::invalid_token);
    EXPECT_GT(state.failure.offset, input.rfind("---"));
  }
  reader.reset_stream(state, "%TAG !x! urn:one:\n--- !x!m 1\n...\n%TAG !x! urn:two:\n--- !x!m 2");
  for (const auto tag : {"urn:one:m", "urn:two:m"}) {
    ASSERT_TRUE(reader.next_document(state));
    ASSERT_TRUE(reader.next_token(state));
    EXPECT_EQ(state.tag, tag);
  }
  EXPECT_FALSE(reader.next_document(state));
  EXPECT_FALSE(reader.error(state));
}

TEST(YamlReader, TagHandlesAreDocumentScoped) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  reader.reset(state, "%TAG !u! urn:units:\n--- !u!meter 3");
  ASSERT_FALSE(state.failure);
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_EQ(state.tag, "urn:units:meter");
  reader.reset(state, "--- !u!meter 3");
  EXPECT_TRUE(state.tag.empty());
  EXPECT_EQ(state.failure.code, ErrorCode::invalid_token);
  for (const auto input :
       {"%TAG !u! urn:a:\n%TAG !u! urn:b:\n--- 3", "%TAG !u! urn:a:\n!u!x 3",
        "%TAG !bad_name! urn:a:\n--- 3", "%TAG !u! urn:bad%xx\n--- 3", "%TAG !!\n--- 3",
        "%TAG !h! urn\n--- !h!invalid 3", "%TAG !u! urn:a: extra\n--- 3"}) {
    reader.reset(state, input);
    EXPECT_TRUE(state.failure) << input;
  }
}

TEST(YamlReader, CollectionTagsFollowTheOpeningEventThroughRollback) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  reader.reset(state, "[&box !box {a: 1}, *box, !<urn:unit:kg> 2]");
  ASSERT_FALSE(state.failure);
  for (int i = 0; i < 6; ++i) ASSERT_TRUE(reader.next_token(state));
  ASSERT_EQ(state.token.type, TokenType::ObjectBegin);
  ASSERT_EQ(state.tag, "!box");
  const auto saved = state.checkpoint();
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_TRUE(state.tag.empty());
  state.rollback(saved);
  EXPECT_EQ(state.tag, "!box");
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(reader.next_token(state));
    EXPECT_TRUE(state.tag.empty());
  }
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_EQ(state.tag, "urn:unit:kg");
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_TRUE(state.tag.empty());
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_TRUE(state.tag.empty());
}

TEST(YamlReader, ExposesNonCoreTagsWithTheirOriginalNodeKinds) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;

  struct Case {
    std::string_view input;
    std::string_view tag;
    TokenType kind;
  };

  for (const auto& [input, tag, kind] :
       {Case{.input = "!!set {a}", .tag = "tag:yaml.org,2002:set", .kind = TokenType::ObjectBegin},
        Case{.input = "!!omap [a: b]",
             .tag = "tag:yaml.org,2002:omap",
             .kind = TokenType::ArrayBegin},
        Case{.input = "!!binary SGk=", .tag = "tag:yaml.org,2002:binary", .kind = TokenType::Scalar},
        Case{.input = "!!timestamp 2025-01-01",
             .tag = "tag:yaml.org,2002:timestamp",
             .kind = TokenType::Scalar}}) {
    reader.reset(state, input);
    ASSERT_FALSE(state.failure) << input;
    ASSERT_TRUE(reader.next_token(state));
    EXPECT_EQ(state.tag, tag);
    EXPECT_EQ(state.token.type, kind);
  }
}

TEST(YamlReader, RejectsInvalidTaggedValues) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  for (const auto input : {"!!bool 1", "!!int 2.5", "!!float 0xFF", "!!str [1]", "!!map [1]",
                           "!!seq {}", "!!null no", "!!int !!str 1", "!!int &a\n!!str 1",
                           "!bad%xx 3", "!missing!meter 3", "!bad|name 3", "!<!> x", "!<$:?> x"}) {
    reader.reset(state, input);
    EXPECT_EQ(state.failure.code, ErrorCode::invalid_token) << input;
  }
}

TEST(YamlReader, ProjectsAnchoredValuesWithTheirOriginalBindings) {
  // Only "result" is projected. Its alias refers back to the skipped row
  // where "id" still denoted 7.
  struct Row {
    hosq::Field<"id", types::Uint64> id;
    hosq::Field<"name", cursor_test::Text> name;
  };

  struct Doc {
    Entry<Key<"result">, Elem<scan::object | decode::to<Row> | store::assign, noop_encoder>> result;
    Field<"first", Elem<decode::skip, noop_encoder>> first;
    Field<"row", Elem<decode::skip, noop_encoder>> row;
    Field<"ignored", Elem<decode::skip, noop_encoder>> ignored;
    Field<"replacement", Elem<decode::skip, noop_encoder>> replacement;
  };

  Doc doc;
  const auto err =
      hosq::detail::parse_value<yaml::Reader<>>(doc,
                                                "first: &id 7\n"
                                                "row: &row {id: *id, name: \"two\\nlines\"}\n"
                                                "ignored: *row\n"
                                                "replacement: &id 9\n"
                                                "result: *row\n");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.result->id, 7U);
  EXPECT_EQ(*doc.result->name, "two\nlines");
}

TEST(YamlReader, CheckpointRestoresNestedAliasCursors) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  reader.reset(state, "[&inner [one], &outer [*inner, two], *outer, three]");
  ASSERT_FALSE(state.failure);
  // Consume the outermost sequence and both anchor definitions.
  for (int i = 0; i < 10; ++i) ASSERT_TRUE(reader.next_token(state));
  // Enter both aliases, then save the position at "one".
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(reader.next_token(state));
  ASSERT_EQ(reader.current_string(state), "one");
  const auto checkpoint = state.checkpoint();
  auto read_suffix = [&]() -> auto {
    EXPECT_TRUE(reader.next_token(state));
    EXPECT_EQ(state.token.type, TokenType::ArrayEnd);
    EXPECT_TRUE(reader.next_token(state));
    EXPECT_EQ(reader.current_string(state), "two");
    EXPECT_TRUE(reader.next_token(state));
    EXPECT_EQ(state.token.type, TokenType::ArrayEnd);
    EXPECT_TRUE(reader.next_token(state));
    EXPECT_EQ(reader.current_string(state), "three");
  };
  read_suffix();
  state.rollback(checkpoint);
  read_suffix();
}

TEST(YamlReader, RejectsUndefinedCyclicAndOverDepthAliases) {
  cursor_test::List<cursor_test::List<types::Int64>> rows;
  const auto err = hosq::detail::parse_value<yaml::Reader<2>>(rows, "[&a [1], *a]");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(rows.value(), (std::vector<std::vector<std::int64_t>>{{1}, {1}}));
  yaml::Reader<2> reader;
  yaml::Reader<2>::state_type state;
  auto error = [&](std::string_view input) -> auto {
    reader.reset(state, input);
    return state.failure.code;
  };
  EXPECT_EQ(error("[&a [1], [*a]]"), ErrorCode::depth_limit_exceeded);
  EXPECT_EQ(error("&a [*a]"), ErrorCode::unsupported_feature);
  EXPECT_EQ(error("[&bad\x01 1]"), ErrorCode::invalid_token);
  EXPECT_EQ(error("[*later, &later 1]"), ErrorCode::invalid_token);
  EXPECT_EQ(error("[&a 1, &b *a]"), ErrorCode::unexpected_token);
}

TEST(YamlReader, ExplicitKeysPreserveSiblingIndentation) {
  struct Row {
    hosq::Field<"missing", types::Null> missing;
    hosq::Field<"present", types::Int64> present;
  };

  cursor_test::List<Elem<scan::object | decode::to<Row> | store::assign, encode::value>> rows;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(rows,
                                                             "- ? missing\n"
                                                             "  # no value for missing\n"
                                                             "  ? 'present'\n"
                                                             "  : 42\n");
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(rows.value().size(), 1U);
  EXPECT_EQ(*rows.value()[0].missing, nullptr);
  EXPECT_EQ(*rows.value()[0].present, 42);
}

TEST(YamlReader, ReadsBlockCollectionKeysIntoTypedMappings) {
  using List = cursor_test::List<cursor_test::Text>;
  using Row = types::Mapping<List, List>;
  cursor_test::List<Row> rows;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(rows,
                                                             "- &outer\n"
                                                             "  &key [&leaf a, *leaf]: *key\n"
                                                             "  [b]: [*leaf]\n"
                                                             "  ?\n"
                                                             "  - c\n"
                                                             "  : [d]\n"
                                                             "- *outer\n");
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(rows.value().size(), 2U);
  for (const auto& row : rows.value()) {
    using Values = std::vector<std::string>;
    EXPECT_EQ(row.entries(), (std::vector<std::pair<Values, Values>>{
                                 {{"a", "a"}, {"a", "a"}}, {{"b"}, {"a"}}, {{"c"}, {"d"}}}));
  }
}

TEST(YamlReader, DistinguishesCollectionKeysFromStandaloneNodes) {
  yaml::Reader<2> reader;
  yaml::Reader<2>::state_type state;
  auto error = [&](std::string_view input) -> auto {
    reader.reset(state, input);
    return state.failure.code;
  };
  EXPECT_EQ(error("[']:', {a: b}] # standalone"), ErrorCode::ok);
  EXPECT_EQ(error("!outer\n!key [a]: b"), ErrorCode::ok);
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_EQ(state.tag, "!outer");
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_EQ(state.tag, "!key");
  EXPECT_EQ(error("!outer\n!inner [a]"), ErrorCode::invalid_token);
  EXPECT_EQ(error("&outer\n&inner [a]"), ErrorCode::invalid_token);
  EXPECT_EQ(error("[[x]]: y"), ErrorCode::depth_limit_exceeded);
  EXPECT_EQ(error("[x,\n y]: z"), ErrorCode::invalid_token);
  EXPECT_EQ(error("? [x,\n y]\n: z"), ErrorCode::ok);
  EXPECT_EQ(error("a: b\n\t[c]: d"), ErrorCode::invalid_token);
  EXPECT_EQ(error("--- [x]: y"), ErrorCode::unexpected_token);
  const std::string limit(1022, 'x');
  EXPECT_EQ(error("[" + limit + "]: y"), ErrorCode::ok);
  EXPECT_EQ(error("[" + limit + "x]: y"), ErrorCode::invalid_token);
}

TEST(YamlReader, EmptyExplicitKeyAtEndOfInput) {
  types::Mapping<types::Null, types::Null> mapping;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(mapping, "?"));
  EXPECT_EQ(mapping.value().size(), 1U);
}

TEST(YamlReader, BlockScalarsLiteralAndFolded) {
  struct BlockDoc {
    hosq::Field<"lit", cursor_test::Text> lit;
    hosq::Field<"strip", cursor_test::Text> strip;
    hosq::Field<"fold", cursor_test::Text> fold;
  };

  const std::string_view input =
      "lit: |\n"
      "  line1\n"
      "  line2\n"
      "strip: |-\n"
      "  no_newline\n"
      "fold: >-\n"
      "  hello\n"
      "  world\n";
  BlockDoc doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(doc, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.lit, "line1\nline2\n");
  EXPECT_EQ(*doc.strip, "no_newline");
  EXPECT_EQ(*doc.fold, "hello world");
}

TEST(YamlReader, NumericLinesRespectFoldingAndRoundToEven) {
  struct Doc {
    hosq::Field<"halfway", types::Float64> halfway;
    hosq::Field<"negative_zero", types::Float64> negative_zero;
    hosq::Field<"denormal", types::Float64> denormal;
    hosq::Field<"folded", cursor_test::Text> folded;
    hosq::Field<"suffix", cursor_test::Text> suffix;
  } doc;

  const auto err = hosq::detail::parse_value<yaml::Reader<>>(
      doc,
      "halfway: 1.00000000000000011102230246251565404236316680908203125\n"
      "negative_zero: -0.0\n"
      "denormal: 4.9406564584124654e-324 # minimum subnormal\n"
      "folded: 123\n  units\n"
      "suffix: 1e+\n");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.halfway, 1.0);
  EXPECT_TRUE(std::signbit(*doc.negative_zero));
  EXPECT_EQ(*doc.denormal, std::numeric_limits<double>::denorm_min());
  EXPECT_EQ(*doc.folded, "123 units");
  EXPECT_EQ(*doc.suffix, "1e+");
}

TEST(YamlReader, FoldsScalarContinuationsWithoutConsumingSiblings) {
  struct Doc {
    hosq::Field<"plain", cursor_test::Text> plain;
    hosq::Field<"quoted", cursor_test::Text> quoted;
    hosq::Field<"alias", cursor_test::Text> alias;
    hosq::Field<"single", cursor_test::Text> single;
  };

  Doc doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(
      doc,
      "plain: false\r\n  alarm\r\n\r\n  again # comment\r\n"
      "quoted: &q \"a\\ \t\r\n  b\\\r\n  c\"\r\n"
      "alias: *q\r\n"
      "single: 'a\n  b\n\n  c'\n");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.plain, "false alarm\nagain");
  EXPECT_EQ(*doc.quoted, "a  bc");
  EXPECT_EQ(*doc.alias, *doc.quoted);
  EXPECT_EQ(*doc.single, "a b\nc");
}

TEST(YamlReader, BlockScalarIndentationAndChomping) {
  cursor_test::List<cursor_test::Text> values;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(
      values, "- |2-\n    a\n  b\n- >+2\n  a\n  b\n\n- |+\n   ");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(values.value(), (std::vector<std::string>{"  a\nb", "a b\n\n", "\n"}));
  cursor_test::Text root;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(root, "--- |\na\nb\n...\n"));
  EXPECT_EQ(root.value(), "a\nb\n");
  for (const auto input : {"x: |\n\t\ny: 1", "x: |02\n  text", "x: |-+\n  text"}) {
    yaml::Reader<> reader;
    yaml::Reader<>::state_type state;
    reader.reset(state, input);
    EXPECT_TRUE(state.failure) << input;
  }
}

TEST(YamlReader, DirectiveWarningsAreDocumentScoped) {
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  constexpr std::string_view input = "%FUTURE x\n%YAML 1.3\n--- {enabled}";
  reader.reset(state, input);
  ASSERT_FALSE(state.failure);
  ASSERT_EQ(state.warnings.size(), 2U);
  EXPECT_EQ(state.warnings[0].offset, 0U);
  EXPECT_EQ(state.warnings[1].offset, input.find("%YAML"));

  struct Options {
    hosq::Field<"enabled", types::Null> enabled;
  } options;

  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(options, input));
  EXPECT_EQ(*options.enabled, nullptr);
  reader.reset(state, "%YAML 01.02\n--- null");
  ASSERT_FALSE(state.failure);
  EXPECT_TRUE(state.warnings.empty());
  reader.reset(state, "%YAML 2.0\n--- null");
  EXPECT_EQ(state.failure.code, ErrorCode::unsupported_feature);
  for (const auto invalid :
       {"%YAML 1.\n--- null", "%YAML 1.x\n--- null", "%YAML 1.2\n%YAML 1.3\n--- null", "%Foo\nnull",
        "\t%YAML 1.2\n--- null"}) {
    reader.reset(state, invalid);
    EXPECT_TRUE(state.failure) << invalid;
  }
}

TEST(YamlReader, BlockScalarBreaksAndIndentedLines) {
  struct Text {
    hosq::Field<"literal", cursor_test::Text> literal;
    hosq::Field<"folded", cursor_test::Text> folded;
  };

  const std::string_view input =
      "literal: |+\r\n\r\n  a\r\n   \r\n  b\r\n\r\n"
      "folded: >-\n  a\n  b\n\n  c\n    indented\n  d\n\n";
  Text doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(doc, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*doc.literal, "\na\n \nb\n\n");
  EXPECT_EQ(*doc.folded, "a b\nc\n  indented\nd");
}

TEST(YamlReader, CompactSequenceOfMappingsAndProjectionSkip) {
  const std::string_view input =
      "- id: 1\n"
      "  extra:\n"
      "    nested: [1, 2, {a: true}]\n"
      "  name: alice\n"
      "- name: bob\n"
      "  ignored: 12345\n"
      "  id: 2\n";
  Elem<scan::array | decode::detail::collect<scan::object | decode::to<ProjectedRecord>> |
           store::assign,
       noop_encoder>
      rows;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(rows, input);
  ASSERT_FALSE(err) << err.detail;
  ASSERT_EQ(rows.value().size(), 2U);
  EXPECT_EQ(*rows.value()[0].id, 1U);
  EXPECT_EQ(*rows.value()[0].name, "alice");
  EXPECT_EQ(*rows.value()[1].id, 2U);
  EXPECT_EQ(*rows.value()[1].name, "bob");
}

TEST(YamlWriter, RoundTripsStructuredRecordsAndEmptyContainers) {
  cursor_test::List<Elem<scan::object | decode::to<YamlRecord> | store::assign, encode::value>> src;
  YamlRecord r1;
  *r1.id = 101;
  *r1.payload->name = "alpha \"quoted\"\nline2";
  *r1.payload->count = 7;
  *r1.payload->ratio = 2.0;
  *r1.payload->ok = true;
  *r1.payload->none = nullptr;
  *r1.payload->values = std::vector<std::int64_t>{1, 2, 3};

  YamlRecord r2;
  *r2.id = 202;
  *r2.payload->name = "beta";
  *r2.payload->count = 0;
  *r2.payload->ratio = -0.25;
  *r2.payload->ok = false;
  *r2.payload->none = nullptr;
  *r2.payload->values = std::vector<std::int64_t>{};

  src.value().push_back(r1);
  src.value().push_back(r2);

  std::string out;
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(src, out));
  EXPECT_FALSE(out.empty());

  cursor_test::List<Elem<scan::object | decode::to<YamlRecord> | store::assign, encode::value>> dst;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(dst, out);
  ASSERT_FALSE(err) << err.detail << "\nYAML:\n" << out;
  ASSERT_EQ(dst.value().size(), 2U);
  EXPECT_EQ(*dst.value()[0].id, 101U);
  EXPECT_EQ(*dst.value()[0].payload->name, "alpha \"quoted\"\nline2");
  EXPECT_EQ(*dst.value()[0].payload->count, 7U);
  EXPECT_DOUBLE_EQ(*dst.value()[0].payload->ratio, 2.0);
  EXPECT_TRUE(*dst.value()[0].payload->ok);
  EXPECT_EQ(*dst.value()[0].payload->values, (std::vector<std::int64_t>{1, 2, 3}));
  EXPECT_EQ(*dst.value()[1].id, 202U);
  EXPECT_EQ(*dst.value()[1].payload->name, "beta");
  EXPECT_FALSE(*dst.value()[1].payload->ok);
  EXPECT_TRUE(dst.value()[1].payload->values->empty());
}

TEST(YamlWriter, IntegralSequencesPreserveLayoutAndLimits) {
  const auto minimum = std::numeric_limits<std::int64_t>::min();
  cursor_test::List<types::Int64> values;
  values.value() = {-33, minimum, 0};

  std::string root;
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(values, root));
  EXPECT_EQ(root, "- -33\n- -9223372036854775808\n- 0\n");

  struct Nested {
    hosq::Field<"values", cursor_test::List<types::Int64>> values;
  } nested;

  *nested.values = values.value();
  std::string block;
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(nested, block));
  EXPECT_EQ(block, "values:\n  - -33\n  - -9223372036854775808\n  - 0\n");

  std::string partial;
  const auto limited_error = (hosq::dump<yaml::Writer<64, 6>>(values, partial));
  EXPECT_TRUE(limited_error);
  EXPECT_EQ(limited_error.code, ErrorCode::output_too_large);
  EXPECT_EQ(partial, "- -33\n");
}

TEST(YamlWriter, FloatingSequencesPreserveScalarSpellings) {
  cursor_test::List<types::Float64> values;
  values.value() = {-0.0,
                    12.0,
                    12.5,
                    1e-7,
                    1.25e-7,
                    std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::quiet_NaN()};
  for (bool reserved : {false, true}) {
    std::string out;
    if (reserved) out.reserve(4096);
    ASSERT_FALSE(hosq::dump<yaml::Writer<>>(values, out));
    EXPECT_EQ(out,
              "- -0.0\n- 12.0\n- 12.5\n- 1.0e-07\n- 1.25e-07\n"
              "- .inf\n- -.inf\n- .nan\n");
  }
}

TEST(YamlWriter, LongEscapedStringsCrossChunkBoundaries) {
  for (const int n : {63, 64, 378, 379, 384, 820}) {
    const auto input = std::string(n, '\x01') + "観測\n\"";
    std::string fast, expected;
    yaml::Writer writer(fast);
    yaml::Writer<64, 8192> reference(expected);
    ASSERT_TRUE(writer.write_string(input));
    ASSERT_TRUE(reference.write_string(input));
    EXPECT_EQ(fast, expected);
  }
}

TEST(YamlWriter, IntegralSequencesCrossBatchBoundaries) {
  cursor_test::List<types::Uint64> values;
  const auto maximum = std::numeric_limits<std::uint64_t>::max();
  values.value().resize(256, maximum);
  std::string expected;
  for (std::size_t i = 0; i < values.value().size(); ++i) expected += "- 18446744073709551615\n";
  std::string root;
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(values, root));
  EXPECT_EQ(root, expected);

  std::string empty;

  values.value().clear();
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(values, empty));
  EXPECT_EQ(empty, "[]\n");
}

TEST(YamlWriter, CustomIndentationForRecordsAndDom) {
  struct Row {
    Field<"id", types::Int64> id;
  };

  struct Config {
    Field<"rows", types::Array<Row>> rows;
  };

  using Wide = yaml::Writer<yaml::WriterOptions{.indent_width = 4}>;
  auto check = []<class T>(Document<T>& doc) -> void {
    doc.assign("rows:\n  - id: 7\n  - id: 8\n");
    ASSERT_FALSE(parse<yaml::Reader<>>(doc));
    std::string out;
    ASSERT_FALSE(dump<Wide>(doc, out));
    EXPECT_EQ(out, "rows:\n    -\n        id: 7\n    -\n        id: 8\n");
    Document<Config> copy;
    copy.assign(out);
    ASSERT_FALSE(parse<yaml::Reader<>>(copy));
    ASSERT_EQ(copy->rows->size(), 2u);
    EXPECT_EQ(*(*copy->rows)[1].id, 8);
  };
  Document<Config> typed;
  Document<> dom;
  check(typed);
  check(dom);
}

TEST(YamlWriter, BatchedIntegerSequencesKeepDeeperIndentation) {
  for (const std::size_t depth : {8, 10, 17}) {
    std::string actual, expected;
    yaml::Writer writer(actual);
    for (std::size_t i = 0; i < depth; ++i) {
      (void)writer.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
      ASSERT_TRUE(writer.write_string("item"));
      if (i != 0) {
        expected += '\n';
        expected.append(2 * i, ' ');
      }
      expected += "item:";
    }
    const std::array<std::int32_t, 2> values{-1, 0};
    ASSERT_TRUE(writer.write_number_array(std::span<const std::int32_t>(values)));
    for (const std::string_view number : {"-1", "0"}) {
      expected += '\n';
      expected.append(2 * depth, ' ');
      expected += "- ";
      expected += number;
    }
    for (std::size_t i = 0; i < depth; ++i)
      (void)writer.write({.length = 0, .type = TokenType::ObjectEnd, .context = 0});
    (void)writer.write({.length = 0, .type = TokenType::End, .context = 0});
    expected += '\n';
    EXPECT_EQ(actual, expected);
  }
}

TEST(YamlWriter, IntegralSequenceReservationsMatchBoundedWriter) {
  // A one-byte element can be narrower than the fixed prefix store. Cover
  // tails shorter than that store as well as buffered, chunked emission.
  std::vector<std::int8_t> data(131);
  for (std::size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<std::int8_t>(static_cast<int>(i) - 128);
  data.back() = std::numeric_limits<std::int8_t>::max();

  for (const auto size : {1, 2, 13, 129, 131}) {
    const auto values = std::span{data}.first(static_cast<std::size_t>(size));
    for (const bool reserved : {false, true}) {
      for (const auto depth : {0, 1, 6, 7, 8, 16, 17}) {
        std::string actual, expected;
        if (reserved) actual.reserve(8192);
        yaml::Writer direct(actual);
        yaml::Writer<64, 8192> bounded(expected);
        auto prefix = [depth](auto& w) -> auto {
          for (int i = 0; i < depth; ++i) {
            (void)w.write({0, TokenType::ObjectBegin, 0});
            ASSERT_TRUE(w.template write_const_key<"nested">());
          }
        };
        auto finish = [depth](auto& w) -> auto {
          for (int i = 0; i < depth; ++i) (void)w.write({0, TokenType::ObjectEnd, 0});
          (void)w.write({0, TokenType::End, 0});
          ASSERT_FALSE(w.error());
        };
        prefix(direct);
        prefix(bounded);
        ASSERT_TRUE(direct.write_number_array(std::span<const std::int8_t>(values)));
        (void)bounded.write({.length = 0, .type = TokenType::ArrayBegin, .context = 0});
        for (const auto n : values) ASSERT_TRUE(bounded.write_number(n));
        (void)bounded.write({.length = 0, .type = TokenType::ArrayEnd, .context = 0});
        finish(direct);
        finish(bounded);
        EXPECT_EQ(actual, expected) << "depth=" << depth << ", size=" << size;
      }
    }
  }
}

struct ScaleYamlNumber {
  auto operator()(std::int32_t value) const -> std::int32_t { return 3 * value; }
};

TEST(YamlWriter, IntegralSequenceSpecializationDoesNotBypassCustomStep) {
  using Item = Elem<types::Int32::decoder_type{}, step<ScaleYamlNumber> | encode::value>;
  cursor_test::List<Item> values;
  values.value() = {1, -2, 0};
  std::string actual;
  actual.reserve(2048);
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(values, actual));
  EXPECT_EQ(actual, "- 3\n- -6\n- 0\n");
}

struct NativeYamlRow {
  hosq::Field<"name", cursor_test::Text> name;
  hosq::Field<"id", types::Uint64> id;
  hosq::Field<"ratio", types::Float64> ratio;
  hosq::Field<"flag", types::Bool> flag;
  hosq::Field<"points", cursor_test::List<types::Float64>> points;
  hosq::Field<"counts", cursor_test::List<types::Int64>> counts;
};

template <class Row>
using NativeYamlRows =
    cursor_test::List<Elem<scan::object | decode::to<Row> | store::assign, encode::value>>;

template <std::size_t Depth = 64, class Row>
void check_yaml_rows(const std::vector<Row>& rows, std::size_t reserve = 0, unsigned nested = 0) {
  using Pipe = typename NativeYamlRows<Row>::encoder_type;
  std::string fast, original;
  fast.reserve(reserve);
  yaml::Writer<Depth> w(fast);
  yaml::Writer<Depth> base(original);
  const auto token = [](auto& writer, TokenType t) -> auto { (void)writer.write({0, t, 0}); };
  for (unsigned i = 0; i < nested; ++i) {
    token(w, TokenType::ArrayBegin);
    token(base, TokenType::ArrayBegin);
  }
  ext::EncodePipeline<decltype(w), Pipe>::encode(rows, w);
  (void)detail::encode_native_value(rows, base);
  for (unsigned i = 0; i < nested; ++i) {
    token(w, TokenType::ArrayEnd);
    token(base, TokenType::ArrayEnd);
  }
  token(w, TokenType::End);
  token(base, TokenType::End);
  EXPECT_EQ(w.error().code, base.error().code);
  EXPECT_EQ(w.error().offset, base.error().offset);
  EXPECT_EQ(w.error().path, base.error().path);
  EXPECT_EQ(w.error().detail, base.error().detail);
  EXPECT_EQ(fast, original);
}

TEST(YamlWriter, NativeRecordBatchesPreserveBytesAndErrors) {
  std::vector<NativeYamlRow> rows(73);
  for (std::size_t i = 0; i < rows.size() - 1; ++i) {
    auto& row = rows[i];
    *row.id = std::numeric_limits<std::uint64_t>::max() - i;
    *row.flag = i % 2 == 0;
    if (i % 3) *row.ratio = -0.0;
    *row.name = i % 3 ? "ASCII" : "escaped \"\\\nα観測🛰️";
    *row.points = std::vector<double>{-0.0, 1.2e210, std::numeric_limits<double>::denorm_min(),
                                      std::numeric_limits<double>::quiet_NaN(),
                                      -std::numeric_limits<double>::infinity()};
    *row.counts = std::vector<std::int64_t>{};
  }
  *rows[17].counts = std::vector<std::int64_t>(2048, std::numeric_limits<std::int64_t>::min());
  for (auto room : {0U, 64U, 4096U, 250000U}) {
    check_yaml_rows(rows, room);
    check_yaml_rows(rows, room, 2);
  }
  check_yaml_rows(rows, 0, 16);
  check_yaml_rows<2>(rows);
  check_yaml_rows<3>(rows, 0, 1);
  check_yaml_rows(std::vector<NativeYamlRow>{});
  std::string controls;
  for (unsigned i = 0; i < 32; ++i) controls.push_back(static_cast<char>(i));
  controls.push_back(127);
  *rows[0].name = controls;
  check_yaml_rows(rows);
  for (auto bad : {"\xc0\x80", "\xf4\x90\x80\x80", "\xe2x\xa1"}) {
    *rows[4].name = bad;
    check_yaml_rows(rows);
  }
}

TEST(YamlWriter, RecordEligibilityPreservesAliasesCustomStepsAndUnusualKeys) {
  std::vector<NativeYamlRow> rows(1);
  *rows[0].name = "start";
  auto& out = *rows[0].name;
  const auto frozen = rows;
  std::string expected = out;
  yaml::Writer w(out), oracle(expected);
  using P = typename NativeYamlRows<NativeYamlRow>::encoder_type;
  ext::EncodePipeline<decltype(w), P>::encode(rows, w);
  (void)detail::encode_native_value(frozen, oracle);
  EXPECT_EQ(out, expected);

  struct Dup {
    hosq::Field<"label", cursor_test::Text> a, b;
  };

  Dup dup;
  *dup.a = "A";
  *dup.b = "B";
  check_yaml_rows(std::vector{dup});

  struct Special {
    hosq::Field<"yes", cursor_test::Text> key;
  };

  Special special;
  *special.key = "quoted key";
  check_yaml_rows(std::vector{special});

  struct Nested {
    hosq::Field<"nested", cursor_test::List<cursor_test::List<types::Int64>>> nested;
  };

  Nested nested;
  *nested.nested = std::vector<std::vector<std::int64_t>>{{1}, {}};
  check_yaml_rows(std::vector{nested});
  using Scaled = Elem<types::Int32::decoder_type{}, step<ScaleYamlNumber> | encode::value>;

  struct Custom {
    hosq::Field<"vals", cursor_test::List<Scaled>> vals;
  };

  Custom custom;
  *custom.vals = std::vector<std::int32_t>{-1, 3};
  check_yaml_rows(std::vector{custom});
}

TEST(YamlWriter, ConstMemberPrefixMatchesBoundedWriter) {
  for (const int depth : {1, 8, 9, 10}) {
    std::string actual, expected;
    yaml::Writer direct(actual);
    yaml::Writer<64, 8192> bounded(expected);
    const auto record = [depth](auto& w) -> auto {
      for (int i = 0; i < depth; ++i) {
        (void)w.write({0, TokenType::ObjectBegin, 0});
        if (i + 1 < depth) ASSERT_TRUE(w.template write_const_key<"nested">());
      }
      ASSERT_TRUE(w.template write_const_key<"x">());
      ASSERT_TRUE(w.write_boolean(true));
      ASSERT_TRUE(w.template write_const_key<"123">());
      ASSERT_TRUE(w.write_null());
      ASSERT_TRUE(w.template write_const_key<"abcdefghijklmnopqrstuvwxyzabcdef">());
      ASSERT_TRUE(w.write_number(42));
      ASSERT_TRUE(w.template write_const_key<"abcdefghijklmnopqrstuvwxyzabcdefg">());
      ASSERT_TRUE(w.write_number(-42));
      for (int i = 0; i < depth; ++i) (void)w.write({0, TokenType::ObjectEnd, 0});
      (void)w.write({0, TokenType::End, 0});
      ASSERT_FALSE(w.error());
    };
    record(direct);
    record(bounded);
    EXPECT_EQ(actual, expected) << "depth=" << depth;
  }
}

TEST(YamlWriter, RuntimeKeysPreserveQuotingAndValidateBeforeWriting) {
  std::string out;
  yaml::Writer writer(out);
  writer.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
  for (const auto* key :
       {"key10000", "_a-0.Z", "true", "FALSE", "ON", "n", "~", "", "日本", "falsehood"}) {
    ASSERT_TRUE(writer.write_string(key));
    ASSERT_TRUE(writer.write_null());
  }
  // The newline before the next key can reallocate the aliased input.
  const auto alias = std::string_view(out).substr(0, 8);
  ASSERT_TRUE(writer.write_string(alias));
  ASSERT_TRUE(writer.write_null());
  const std::string expected =
      "key10000: null\n_a-0.Z: null\n\"true\": null\n\"FALSE\": null\n"
      "\"ON\": null\n\"n\": null\n\"~\": null\n\"\": null\n\"日本\": null\n"
      "falsehood: null\nkey10000: null";
  ASSERT_EQ(out, expected);
  ASSERT_FALSE(writer.write_string("valid_prefix\xff"));
  EXPECT_EQ(writer.error().code, ErrorCode::invalid_utf8);
  EXPECT_EQ(writer.error().offset, expected.size());
  EXPECT_EQ(out, expected);

  std::string limited;
  yaml::Writer<64, 3> bounded(limited);
  bounded.write({.length = 0, .type = TokenType::ObjectBegin, .context = 0});
  ASSERT_FALSE(bounded.write_string("abc\xff"));
  EXPECT_EQ(bounded.error().code, ErrorCode::output_too_large);
  EXPECT_TRUE(limited.empty());
}

TEST(YamlWriter, ShortQuotedStringsMatchBoundedWriter) {
  const std::vector<std::string> samples{{},
                                         "ascii",
                                         "abcdefghijklmnopqrstuvw",
                                         "abcdefg\"hijklmnop",
                                         "abcdefgh\\ijklmnop",
                                         "abcdefg\nijklmnop",
                                         ("abcdefg\x7f"
                                          "hij"),
                                         ("abcdefgh\xe6\x82\x9f"
                                          "ijklmnop"),
                                         std::string(61, 'a'),
                                         std::string(62, 'b'),
                                         std::string(63, 'c')};
  cursor_test::List<cursor_test::Text> values;
  values.value() = samples;
  std::string fast, reference;

  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(values, fast));
  ASSERT_FALSE((hosq::dump<yaml::Writer<64, 4096>>(values, reference)));
  EXPECT_EQ(fast, reference);
  cursor_test::List<cursor_test::Text> decoded;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(decoded, fast));
  EXPECT_EQ(decoded.value(), samples);

  for (const std::size_t n : {0, 7, 8, 15, 62}) {
    auto invalid = std::string(n, 'a') + "\xff";
    std::string actual;
    yaml::Writer writer(actual);
    ASSERT_FALSE(writer.write_string(invalid));
    EXPECT_EQ(writer.error().code, ErrorCode::invalid_utf8);
    EXPECT_TRUE(actual.empty());
  }
}

TEST(YamlWriter, ShortEscapesMatchBoundedWriterAtWorstCaseLimit) {
  std::string controls;
  for (int i = 0; i <= 31; ++i) controls.push_back(static_cast<char>(i));
  controls += "\x7f\"\\日本";
  for (const std::size_t n : {62, 63, 64, 127}) {
    const std::string value(n, '\x01');
    std::string fast, reference;
    yaml::Writer fast_writer(fast);
    yaml::Writer<64, 4096> reference_writer(reference);
    const auto map = [&](auto& writer) -> auto {
      writer.write({0, TokenType::ObjectBegin, 0});
      ASSERT_TRUE(writer.write_string(controls));
      ASSERT_TRUE(writer.write_string(value));
      writer.write({0, TokenType::ObjectEnd, 0});
      writer.write({0, TokenType::End, 0});
      ASSERT_FALSE(writer.error());
    };
    map(fast_writer);
    map(reference_writer);
    EXPECT_EQ(fast, reference) << "value bytes=" << n;
    EXPECT_NE(fast.find("\\u0001"), std::string::npos);
  }

  std::string out = "quote=\" and slash=\\";
  out.reserve(256);
  const std::string_view source(out);
  yaml::Writer alias_writer(out);
  ASSERT_TRUE(alias_writer.write_string(source));
  EXPECT_EQ(out, "quote=\" and slash=\\\"quote=\\\" and slash=\\\\\"");
}

TEST(YamlWriter, NonFiniteFloatsAndSpecialKeys) {
  struct SpecialDoc {
    hosq::Field<"pos_inf", types::Float64> pos_inf;
    hosq::Field<"neg_inf", types::Float64> neg_inf;
    hosq::Field<"not_num", types::Float64> not_num;
    hosq::Field<"true", cursor_test::Text> reserved_key;
  };

  SpecialDoc src;
  *src.pos_inf = std::numeric_limits<double>::infinity();
  *src.neg_inf = -std::numeric_limits<double>::infinity();
  *src.not_num = std::numeric_limits<double>::quiet_NaN();
  *src.reserved_key = "yes";

  std::string out;
  ASSERT_FALSE(hosq::dump<yaml::Writer<>>(src, out));

  SpecialDoc dst;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(dst, out);
  ASSERT_FALSE(err) << err.detail << "\nYAML:\n" << out;
  EXPECT_TRUE(std::isinf(*dst.pos_inf) && *dst.pos_inf > 0);
  EXPECT_TRUE(std::isinf(*dst.neg_inf) && *dst.neg_inf < 0);
  EXPECT_TRUE(std::isnan(*dst.not_num));
  EXPECT_EQ(*dst.reserved_key, "yes");
}

TEST(YamlReader, RejectsMalformedInputsAndDepthLimit) {
  struct Tiny {
    hosq::Field<"a", types::Int64> a;
  };

  Tiny t;
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<>>(t, ""));
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<>>(t, "\xff\xfe"));
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<>>(t, "a: \"unterminated"));
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<>>(t, "\ta: 1\n"));
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<>>(t, "{a: 1"));
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<>>(t, "a: 1\n...\nextra: 2\n"));

  Elem<decode::skip, noop_encoder> any;
  EXPECT_TRUE(hosq::detail::parse_value<yaml::Reader<2>>(any, "[[[1]]]"));
}

TEST(YamlReader, BorrowedStringViewRequiresCallerInputBacking) {
  struct Borrowed {
    Entry<Key<"name">, Elem<scan::scalar | decode::string_view | store::assign, noop_encoder>> name;
  };

  // Plain unescaped scalar borrows directly from caller's input buffer.
  const std::string plain_input = "name: alice\n";
  Borrowed plain;
  const auto ok = hosq::detail::parse_value<yaml::Reader<>>(plain, plain_input);
  ASSERT_FALSE(ok) << ok.detail;
  EXPECT_EQ(*plain.name, "alice");
  EXPECT_GE(plain.name->data(), plain_input.data());
  EXPECT_LE(plain.name->data() + plain.name->size(), plain_input.data() + plain_input.size());

  // Escaped or folded strings live in reader state's temporary pool and must
  // not escape as dangling string_views; owned cursor_test::Text handles them.
  Borrowed escaped;
  const auto esc_err =
      hosq::detail::parse_value<yaml::Reader<>>(escaped, "name: \"hello\\nworld\"\n");
  EXPECT_EQ(esc_err.code, ErrorCode::unsupported_type);

  // decode::string_source borrows the raw slice inside caller's input buffer
  // (never state.pool), while cursor_test::Text resolves escapes into owned
  // memory.
  struct BorrowedSource {
    Entry<Key<"name">, Elem<scan::scalar | decode::string_source | store::assign, noop_encoder>>
        name;
  };

  const std::string esc_input = "name: \"hello\\nworld\"\n";
  BorrowedSource src;
  const auto src_err = hosq::detail::parse_value<yaml::Reader<>>(src, esc_input);
  ASSERT_FALSE(src_err) << src_err.detail;
  EXPECT_EQ(*src.name, "\"hello\\nworld\"");
  EXPECT_GE(src.name->data(), esc_input.data());
  EXPECT_LE(src.name->data() + src.name->size(), esc_input.data() + esc_input.size());

  struct OwnedDoc {
    hosq::Field<"name", cursor_test::Text> name;
  };

  OwnedDoc owned;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(owned, esc_input));
  EXPECT_EQ(*owned.name, "hello\nworld");

  Borrowed block;
  const auto blk_err =
      hosq::detail::parse_value<yaml::Reader<>>(block, "name: |\n  line1\n  line2\n");
  EXPECT_EQ(blk_err.code, ErrorCode::unsupported_type);

  // Constant schema keys still match decoded escaped keys via match_const_key.
  struct EscapedKeyDoc {
    hosq::Field<"a\nb", types::Int64> val;
  };

  EscapedKeyDoc kd;
  const auto kd_err = hosq::detail::parse_value<yaml::Reader<>>(kd, "\"a\\nb\": 42\n");
  ASSERT_FALSE(kd_err) << kd_err.detail;
  EXPECT_EQ(*kd.val, 42);
}

TEST(YamlReader, LargeSingleScalarDoesNotOverReserveEvents) {
  const std::string input = std::string(65536, 'a');
  yaml::Reader<> reader;
  yaml::Reader<>::state_type state;
  reader.reset(state, input);
  ASSERT_FALSE(state.failure);
  EXPECT_EQ(state.events.size(), 1U);
  EXPECT_LE(state.events.capacity(), 512U);
}

TEST(YamlReader, ErrorPathReportsTailOverflowOnWideDocument) {
  std::string input;
  for (int i = 0; i < 256; ++i) {
    input += "k" + std::to_string(i) + ": " + (i == 255 ? "999" : "1") + "\n";
  }
  types::Mapping<cursor_test::Text, types::Uint8> doc;
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(doc, input);
  ASSERT_TRUE(err);
  ASSERT_EQ(err.path.size(), 1U);
  EXPECT_EQ(err.path[0].name, "k255");
}

TEST(YamlReader, StripsUtf8BomAndRejectsRawControlCharacters) {
  struct Config {
    hosq::Field<"port", types::Uint16> port;
  };

  Config cfg;
  const std::string bom_input =
      "\xEF\xBB\xBF"
      "port: 80\n";
  const auto err = hosq::detail::parse_value<yaml::Reader<>>(cfg, bom_input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*cfg.port, 80U);

  struct TextDoc {
    hosq::Field<"val", cursor_test::Text> val;
  };

  TextDoc bad;
  const std::string ctrl_input(
      "val: a\x01"
      "b\n",
      9);
  const auto ctrl_err = hosq::detail::parse_value<yaml::Reader<>>(bad, ctrl_input);
  EXPECT_EQ(ctrl_err.code, ErrorCode::invalid_token);
}

}  // namespace
