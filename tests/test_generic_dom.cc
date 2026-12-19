#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hosq/decoder.hh"
#include "hosq/dom.hh"
#include "hosq/element.hh"
#include "hosq/encoder.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/extended_value_types.hh"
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
#include "hosq/hosq.hh"
#include "hosq/pipeline.hh"
#include "hosq/pipeline/dom.hh"
#include "hosq/pipeline/encode.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/types.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;
using enum DomKind;

struct ExtractTitleFn {
  auto operator()(const Dom& dom) const -> std::string {
    if (const auto sv = dom["title"].as<String>()) return std::string(*sv);
    return {};
  }
};

inline constexpr auto extract_title = step<ExtractTitleFn>;

struct TypedPayload {
  Entry<Key<"id">, types::Int64> id;
  Entry<Key<"name">, cursor_test::Text> name;
  Entry<Key<"tags">, cursor_test::List<cursor_test::Text>> tags;
};

struct EnvelopeWithObjectDom {
  Entry<Key<"kind">, cursor_test::Text> kind;
  Entry<Key<"payload">, Elem<scan::object | decode::dom | store::once, encode::dom>> payload;
};

struct EnvelopeWithTransform {
  Entry<Key<"meta">, Elem<scan::object | decode::dom | extract_title | store::once, encode::value>>
      title;
};

struct EnvelopeWithArrayDom {
  Entry<Key<"items">, Elem<scan::array | decode::dom | store::once, encode::dom>> items;
};

struct EnvelopeWithScalarDom {
  Entry<Key<"value">, Elem<scan::scalar | decode::dom | store::once, encode::dom>> value;
};

TEST(GenericDom, ScanObjectDecodeDomAndDownstreamDecode) {
  constexpr std::string_view input =
      R"({"kind":"user","payload":{"id":42,"name":"alice","tags":["a","b"]}})";

  EnvelopeWithObjectDom env;
  const auto err = hosq::detail::decode_into<json::FastReader<>>(env, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*env.kind, "user");
  ASSERT_TRUE((*env.payload).is<Object>());
  EXPECT_EQ((*env.payload).size(), 3u);

  const auto id = (*env.payload).at("id");
  ASSERT_TRUE(id.has_value());
  EXPECT_EQ(id->as<Int64>(), 42);
  EXPECT_EQ(id->as<int>(), 42);

  // Downstream typed decode from captured hosq::Dom via DomReader.
  TypedPayload typed;
  const auto dom_err = hosq::detail::decode_into<DomReader>(typed, *env.payload);
  ASSERT_FALSE(dom_err) << dom_err.detail;
  EXPECT_EQ(*typed.id, 42);
  EXPECT_EQ(*typed.name, "alice");
  ASSERT_EQ((*typed.tags).size(), 2u);
  EXPECT_EQ((*typed.tags)[0], "a");
  EXPECT_EQ((*typed.tags)[1], "b");
}

TEST(GenericDom, ScanObjectDecodeDomFeedsDownstreamPipelineStep) {
  constexpr std::string_view input = R"({"meta":{"title":"hello","n":1}})";
  EnvelopeWithTransform env;
  const auto err = hosq::detail::decode_into<json::FastReader<>>(env, input);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*env.title, "hello");
}

TEST(GenericDom, ScanTypeChecksRejectMismatchedKinds) {
  {
    EnvelopeWithObjectDom env;
    const auto err =
        hosq::detail::decode_into<json::FastReader<>>(env, R"({"kind":"x","payload":[1,2]})");
    EXPECT_EQ(err.code, ErrorCode::type_mismatch);
  }
  {
    EnvelopeWithArrayDom env;
    const auto err = hosq::detail::decode_into<json::FastReader<>>(env, R"({"items":{"a":1}})");
    EXPECT_EQ(err.code, ErrorCode::type_mismatch);
  }
  {
    EnvelopeWithScalarDom env;
    const auto err = hosq::detail::decode_into<json::FastReader<>>(env, R"({"value":[1]})");
    EXPECT_EQ(err.code, ErrorCode::type_mismatch);
  }
}

TEST(GenericDom, ScanArrayAndScalarCapture) {
  {
    EnvelopeWithArrayDom env;
    const auto err =
        hosq::detail::decode_into<json::Reader<>>(env, R"({"items":[1,true,"hi",null,3.5]})");
    ASSERT_FALSE(err) << err.detail;
    const auto& arr = *env.items;
    ASSERT_TRUE(arr.is<Array>());
    ASSERT_EQ(arr.size(), 5u);

    EXPECT_TRUE(arr[0].is<Int64>());
    EXPECT_TRUE((arr[0].is<Int64, Uint64, Double>()));
    EXPECT_EQ(arr[0].as<Int64>(), 1);

    EXPECT_TRUE(arr[1].is<Bool>());
    EXPECT_TRUE(arr[1].is<bool>());
    EXPECT_EQ(arr[1].as<Bool>(), true);

    EXPECT_TRUE(arr[2].is<String>());
    EXPECT_EQ(arr[2].as<String>(), "hi");

    EXPECT_TRUE(arr[3].is<Null>());
    EXPECT_TRUE(arr[3].is<std::nullptr_t>());
    EXPECT_EQ(arr[3].as<Null>(), nullptr);

    EXPECT_TRUE(arr[4].is<Double>());
    EXPECT_TRUE(arr[4].is<float>());
    const auto d = arr[4].as<Double>();
    ASSERT_TRUE(d.has_value());
    EXPECT_DOUBLE_EQ(*d, 3.5);
    const auto f = arr[4].as<float>();
    ASSERT_TRUE(f.has_value());
    EXPECT_FLOAT_EQ(*f, 3.5f);
  }
  {
    EnvelopeWithScalarDom env;
    const auto err =
        hosq::detail::decode_into<json::FastReader<>>(env, R"({"value":"line1\nline2"})");
    ASSERT_FALSE(err) << err.detail;
    EXPECT_EQ((*env.value).as<String>(), "line1\nline2");
  }
}

template <class Writer, class Reader>
void expect_cross_format_roundtrip(const Dom& original) {
  Elem<decode::dom | store::assign, encode::dom> out_elem;
  out_elem.value() = original;

  std::string encoded;
  Writer writer(encoded);
  hosq::detail::Encoder<Writer> enc(writer);
  ASSERT_TRUE(enc.encode(out_elem)) << writer.error().detail;

  Elem<decode::dom | store::assign, encode::value> in_elem;
  const auto dec_err = hosq::detail::decode_into<Reader>(in_elem, std::string_view(encoded));
  ASSERT_FALSE(dec_err) << dec_err.detail;
  EXPECT_EQ(in_elem.value(), original);
}

TEST(GenericDom, CrossFormatRoundTripAcrossAllSevenFormats) {
  constexpr std::string_view json_input =
      R"({"flag":true,"neg":-7,"pos":42,"real":2.5,"text":"hello\nworld","nums":[1,2,3],"nested":{"ok":false}})";

  Elem<decode::dom | store::assign, encode::value> root;
  const auto err = hosq::detail::decode_into<json::FastReader<>>(root, json_input);
  ASSERT_FALSE(err) << err.detail;
  ASSERT_TRUE(root.value().is<Object>());

  expect_cross_format_roundtrip<json::Writer<>, json::FastReader<>>(root.value());
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(root.value());
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(root.value());
  expect_cross_format_roundtrip<bson::Writer<>, bson::Reader<>>(root.value());
  expect_cross_format_roundtrip<flexbuffers::Writer<>, flexbuffers::Reader<>>(root.value());
  expect_cross_format_roundtrip<toml::Writer<>, toml::Reader<>>(root.value());
  expect_cross_format_roundtrip<yaml::Writer<>, yaml::Reader<>>(root.value());
}

TEST(GenericDom, DirectOutputPreservesPrefixAcrossGrowthAndDepthFailure) {
  Dom doc = Dom::object();
  doc["text"] = std::string(4096, '\x01');
  doc.ensure_object("nested")["id"] = 42;

  auto check = [&]<class Writer>(bool success) -> void {
    SCOPED_TRACE(::testing::PrintToString(WriterTraits<Writer>::format));
    std::string actual = "prefix";
    std::string expected = actual;
    Writer direct(actual);
    Writer reference(expected);
    ASSERT_EQ(ext::EncodeDomDefault<Writer>{}(doc.view(), reference), success)
        << reference.error().detail;
    ASSERT_EQ(ext::EncodeDom<Writer>{}(doc.view(), direct), success);
    if (success) {
      (void)direct.write({0, TokenType::End, 0});
      (void)reference.write({0, TokenType::End, 0});
    }
    EXPECT_EQ(actual, expected);
    EXPECT_TRUE(actual.starts_with("prefix"));
    EXPECT_EQ(direct.error().is_ok(), success);
    EXPECT_EQ(direct.error().code, reference.error().code);
    EXPECT_EQ(direct.error().offset, reference.error().offset);
  };
  check.template operator()<json::Writer<>>(true);
  check.template operator()<json::Writer<1>>(false);
  check.template operator()<cbor::Writer<>>(true);
  check.template operator()<cbor::Writer<1>>(false);
  check.template operator()<bson::Writer<>>(true);
  check.template operator()<bson::Writer<1>>(false);
  check.template operator()<toml::Writer<>>(true);
  check.template operator()<toml::Writer<1>>(false);
  check.template operator()<yaml::Writer<>>(true);
  check.template operator()<yaml::Writer<1>>(false);
}

TEST(GenericDom, YamlUsesOneLineBreakAtEveryIndentationDepth) {
  for (std::size_t levels : {1u, 15u, 16u, 17u}) {
    SCOPED_TRACE(levels);
    std::string wire;
    std::string expected;
    for (std::size_t i = 0; i < levels; ++i) {
      wire += R"({"key":)";
      expected += std::string(2 * i, ' ') + "key:\n";
    }
    wire += "[1,2.5,true]" + std::string(levels, '}');
    for (auto value : {"1", "2.5", "true"})
      expected += std::string(2 * levels, ' ') + "- " + value + "\n";
    Dom doc;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, wire));
    std::string actual;
    ASSERT_FALSE(dump<yaml::Writer<>>(doc, actual));
    EXPECT_EQ(actual, expected);
  }
}

TEST(GenericDom, PreservesExtendedTypesAndBinary) {
  // MessagePack binary + instant + extension.
  {
    struct MsgPackDoc {
      Entry<Key<"bin">, types::Bytes> bin;
      Entry<Key<"ts">, types::Instant> ts;
      Entry<Key<"ext">, types::Extension> ext;
    };

    MsgPackDoc src;
    (*src.bin).value = {std::byte{0xde}, std::byte{0xad}};
    *src.ts = InstantValue{.seconds = 1700000000, .nanoseconds = 123456};
    *src.ext = ExtensionValue{.type = 7, .payload = {std::byte{0x42}}};

    std::string wire;
    msgpack::Writer<> writer(wire);
    hosq::detail::Encoder<msgpack::Writer<>> enc(writer);
    ASSERT_TRUE(enc.encode(src)) << writer.error().detail;

    Elem<decode::dom | store::assign, encode::dom> dom_elem;
    ASSERT_FALSE(hosq::detail::decode_into<msgpack::Reader<>>(dom_elem, std::string_view(wire)));

    const auto& d = dom_elem.value();
    ASSERT_TRUE(d.is<Object>());
    EXPECT_EQ(d["bin"].as<Binary>(), *src.bin);
    EXPECT_EQ(d["ts"].as<Instant>(), *src.ts);
    EXPECT_EQ(d["ext"].as<Extension>(), *src.ext);

    // Replay back to typed MsgPackDoc via DomReader.
    MsgPackDoc dst;
    ASSERT_FALSE(hosq::detail::decode_into<DomReader>(dst, d));
    EXPECT_EQ(*dst.bin, *src.bin);
    EXPECT_EQ(*dst.ts, *src.ts);
    EXPECT_EQ(*dst.ext, *src.ext);
  }

  // TOML local date/time/datetime/offset datetime.
  {
    constexpr std::string_view toml_input =
        "d = 2026-12-07\n"
        "t = 12:34:56\n"
        "dt = 2026-12-07T12:34:56\n"
        "odt = 2026-12-07T12:34:56+09:00\n";
    Elem<decode::dom | store::assign, encode::dom> dom_elem;
    const auto err = hosq::detail::decode_into<toml::Reader<>>(dom_elem, toml_input);
    ASSERT_FALSE(err) << err.detail;
    const auto& d = dom_elem.value();
    EXPECT_TRUE(d["d"].is<LocalDate>());
    EXPECT_TRUE(d["t"].is<LocalTime>());
    EXPECT_TRUE(d["dt"].is<LocalDateTime>());
    EXPECT_TRUE(d["odt"].is<OffsetDateTime>());

    std::string reencoded;
    toml::Writer<> writer(reencoded);
    hosq::detail::Encoder<toml::Writer<>> enc(writer);
    ASSERT_TRUE(enc.encode(dom_elem)) << writer.error().detail;

    Elem<decode::dom | store::assign, encode::dom> dom_elem2;
    ASSERT_FALSE(hosq::detail::decode_into<toml::Reader<>>(dom_elem2, std::string_view(reencoded)));
    EXPECT_EQ(dom_elem2.value(), d);
  }
}

TEST(GenericDom, DepthLimitAndEmptyDomErrors) {
  {
    Elem<decode::dom_with_depth<2> | store::assign, encode::dom> elem;
    const auto err = hosq::detail::decode_into<json::FastReader<>>(elem, R"([[[1]]])");
    EXPECT_EQ(err.code, ErrorCode::depth_limit_exceeded);
  }
  {
    Elem<decode::dom | store::assign, encode::dom> elem;
    std::string out;
    json::Writer<> writer(out);
    hosq::detail::Encoder<json::Writer<>> enc(writer);
    EXPECT_FALSE(enc.encode(elem));
    EXPECT_EQ(writer.error().code, ErrorCode::invalid_state);
  }
}

TEST(GenericDom, OperatorBracketChainingAndMissingLookups) {
  constexpr std::string_view input =
      R"({"users":[{"id":1,"name":"alice","tags":["dev"]},{"id":2,"name":"bob","tags":["qa","ops"]}],"nil":null})";

  Elem<decode::dom | store::assign, encode::dom> root;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(root, input));
  const Dom& dom = root.value();

  EXPECT_EQ(dom["users"][0]["name"].as<String>(), "alice");
  EXPECT_EQ(dom["users"][1]["id"].as<Int64>(), 2);
  EXPECT_EQ(dom["users"][1]["tags"][1].as<std::string_view>(), "ops");

  // Null value is present (not empty), whereas missing lookups are empty.
  const DomView nil = dom["nil"];
  EXPECT_TRUE(static_cast<bool>(nil));
  EXPECT_TRUE(nil.is<Null>());

  const DomView missing = dom["missing"][0]["deep"];
  EXPECT_FALSE(static_cast<bool>(missing));
  EXPECT_TRUE(missing.empty());
  EXPECT_FALSE(missing.is<Null>());
  EXPECT_EQ(missing.as<Int64>(), std::nullopt);

  EXPECT_TRUE(dom["users"][-1].empty());
  EXPECT_TRUE(dom["users"][99].empty());
  EXPECT_TRUE(dom["users"]["not_an_object"].empty());
  EXPECT_TRUE(dom[0].empty());
}

TEST(GenericDom, ArrayViewAndObjectViewIterationAndPositionalAccess) {
  static_assert(std::forward_iterator<DomArrayView::Iterator>);
  static_assert(std::forward_iterator<DomObjectView::Iterator>);

  constexpr std::string_view input =
      R"({"arr":[10,20,30],"empty_arr":[],"obj":{"first":1,"second":"two","third":[true,false]},"empty_obj":{}})";

  Elem<decode::dom | store::assign, encode::dom> root;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(root, input));
  const DomView v = root.value();

  const auto arr = v["arr"].as<Array>();
  ASSERT_TRUE(arr.has_value());
  EXPECT_EQ(arr->size(), 3u);
  EXPECT_FALSE(arr->empty());
  EXPECT_EQ((*arr)[0].as<Int64>(), 10);
  EXPECT_EQ((*arr)[2].as<Int64>(), 30);
  EXPECT_TRUE((*arr)[-1].empty());
  EXPECT_TRUE((*arr)[3].empty());

  std::vector<std::int64_t> collected;
  for (const DomView elem : *arr) {
    const auto value = elem.as<Int64>();
    ASSERT_TRUE(value.has_value());
    collected.push_back(*value);
  }
  EXPECT_EQ(collected, (std::vector<std::int64_t>{10, 20, 30}));

  const auto empty_arr = v["empty_arr"].as<Array>();
  ASSERT_TRUE(empty_arr.has_value());
  EXPECT_TRUE(empty_arr->empty());
  EXPECT_EQ(empty_arr->begin(), empty_arr->end());

  const auto obj = v["obj"].as<Object>();
  ASSERT_TRUE(obj.has_value());
  EXPECT_EQ(obj->size(), 3u);
  EXPECT_FALSE(obj->empty());

  // Positional pair access yields DomObjectView::Pair {key, value}.
  const auto [k0, v0] = (*obj)[0];
  EXPECT_EQ(k0, "first");
  EXPECT_EQ(v0.as<Int64>(), 1);

  const auto [k1, v1] = (*obj)[1];
  EXPECT_EQ(k1, "second");
  EXPECT_EQ(v1.as<String>(), "two");

  const auto [k2, v2] = (*obj)[2];
  EXPECT_EQ(k2, "third");
  EXPECT_EQ(v2[1].as<Bool>(), false);

  EXPECT_FALSE(static_cast<bool>((*obj)[-1]));
  EXPECT_FALSE(static_cast<bool>((*obj)[3]));
  EXPECT_EQ((*obj)["second"].as<String>(), "two");

  std::vector<std::string> keys;
  for (const auto [key, val] : *obj) {
    EXPECT_TRUE(static_cast<bool>(val));
    const auto name = key.as<String>();
    ASSERT_TRUE(name.has_value());
    keys.emplace_back(*name);
  }
  EXPECT_EQ(keys, (std::vector<std::string>{"first", "second", "third"}));

  const auto empty_obj = v["empty_obj"].as<Object>();
  ASSERT_TRUE(empty_obj.has_value());
  EXPECT_TRUE(empty_obj->empty());
  EXPECT_EQ(empty_obj->begin(), empty_obj->end());
}

TEST(GenericDom, SubDomViewReplayAndReencode) {
  constexpr std::string_view input =
      R"({"wrap":{"payload":{"id":99,"name":"carol","tags":["x","y"]}}})";

  Elem<decode::dom | store::assign, encode::dom> root;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(root, input));

  const DomView sub = root.value()["wrap"]["payload"];
  ASSERT_TRUE(sub.is<Object>());

  // Decode directly from a subDOM DomView via DomReader.
  TypedPayload typed;
  const auto dom_err = hosq::detail::decode_into<DomReader>(typed, sub);
  ASSERT_FALSE(dom_err) << dom_err.detail;
  EXPECT_EQ(*typed.id, 99);
  EXPECT_EQ(*typed.name, "carol");
  EXPECT_EQ(*typed.tags, (std::vector<std::string>{"x", "y"}));

  // Encode directly from a subDOM DomView.
  std::string out;
  json::Writer<> writer(out);
  ASSERT_TRUE(hosq_encode_custom_value(sub, writer)) << writer.error().detail;
  EXPECT_EQ(out, R"({"id":99,"name":"carol","tags":["x","y"]})");
}

TEST(GenericDom, MutableDomBuildFromScratch) {
  Dom doc = Dom::object();
  ASSERT_TRUE(doc.is<Object>());
  EXPECT_EQ(doc.size(), 0u);

  doc["id"] = 42;
  doc["name"] = "alice";
  doc["active"] = true;
  doc["score"] = 9.5;
  doc["nothing"] = nullptr;

  DomRef tags = doc["tags"];
  tags = Dom::array();
  ASSERT_TRUE(tags.is<Array>());
  tags.push_back("dev");
  tags.push_back("cpp");

  DomRef meta = doc["meta"];
  meta = Dom::object();
  ASSERT_TRUE(meta.is<Object>());
  meta["role"] = "admin";
  meta.set("level", std::uint64_t{3});
  const std::uint64_t big = (std::uint64_t{1} << 63) + 5;
  meta.set("big", big);

  EXPECT_EQ(doc.size(), 7u);
  EXPECT_EQ(doc["id"].as<Int64>(), 42);
  EXPECT_EQ(doc["name"].as<String>(), "alice");
  EXPECT_EQ(doc["active"].as<Bool>(), true);
  const auto score = doc["score"].as<Double>();
  ASSERT_TRUE(score.has_value());
  EXPECT_DOUBLE_EQ(*score, 9.5);
  EXPECT_TRUE(doc["nothing"].is<Null>());
  EXPECT_EQ(doc["tags"][0].as<String>(), "dev");
  EXPECT_EQ(doc["tags"][1].as<String>(), "cpp");
  EXPECT_EQ(doc["meta"]["role"].as<String>(), "admin");
  EXPECT_EQ(doc["meta"]["level"].as<std::uint64_t>(), 3u);
  EXPECT_EQ(doc["meta"]["big"].as<Uint64>(), big);

  std::string out;
  json::Writer<> writer(out);
  ASSERT_TRUE(hosq_encode_custom_value(doc, writer)) << writer.error().detail;
  EXPECT_EQ(
      out,
      R"({"id":42,"name":"alice","active":true,"score":9.5,"nothing":null,"tags":["dev","cpp"],"meta":{"role":"admin","level":3,"big":9223372036854775813}})");

  // Array root built from scratch.
  Dom arr = Dom::array();
  arr.push_back(1);
  arr.push_back("two");
  arr.emplace_object()["k"] = "v";
  EXPECT_EQ(arr.size(), 3u);
  EXPECT_EQ(arr[2]["k"].as<String>(), "v");

  // Null root.
  Dom nil = Dom::null();
  EXPECT_TRUE(nil.is<Null>());
  EXPECT_FALSE(nil.empty());
}

TEST(GenericDom, NestedJsonArraysRetainSiblingAndAppendLinks) {
  // Grow the node vector while several arrays are still open.
  std::string input = R"([[],[1,[[],[)";
  for (int i = 0; i < 256; ++i) input += "0,";
  input += R"(2],3],4], {"items":[[],[5]]},6])";
  Dom fast;

  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(fast, input));
  ASSERT_EQ(fast[1][1][1].size(), 257u);
  fast[0].push_back(7);
  fast[1][1][1].push_back(8);
  fast[2]["items"].push_back(9);
  EXPECT_EQ(fast[0][0].as<Int64>(), 7);
  EXPECT_EQ(fast[1][1][1][257].as<Int64>(), 8);
  EXPECT_EQ(fast[2]["items"][2].as<Int64>(), 9);
  EXPECT_EQ(fast[3].as<Int64>(), 6);
}

TEST(GenericDom, JsonWriterCopiesLongPlainKeysAndValuesAtBlockBoundaries) {
  for (int size : {1023, 1024, 1025, 1151, 1152, 4038, 4096}) {
    std::string text;
    for (int i = 0; i < size; ++i) text += static_cast<char>('a' + i % 23);
    const auto wire = "{\"" + text + "\":\"" + text + R"(","end":42})";
    Dom dom;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(dom, wire));
    std::string out;
    ASSERT_FALSE(dump<json::Writer<>>(dom, out));
    EXPECT_EQ(out, wire) << size;
  }
}

TEST(GenericDom, JsonWriterFollowsEditedIntegerArrayLinks) {
  Dom dom;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(
      dom, "[-9223372036854775808,-1000000000000000000,0,1,2,3,4,5,6,7,8]"));
  ASSERT_TRUE(dom.erase(3));
  dom.push_back("tail");
  std::string out;
  ASSERT_FALSE(dump<json::Writer<>>(dom, out));
  EXPECT_EQ(out, R"([-9223372036854775808,-1000000000000000000,0,2,3,4,5,6,7,8,"tail"])");
}

TEST(GenericDom, JsonArrayDelimitersAndDepth) {
  for (const auto* input : {"[[1],]", "[[1,]]", "[[,]]", "[[] []]", "[[1]"}) {
    Dom dom;
    EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(dom, input)) << input;
  }
  Elem<decode::dom_with_depth<3> | store::assign, encode::dom> elem;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(elem, "[[[]],[[1]],[]]"));
}

TEST(GenericDom, JsonIntegerAccumulationBoundaries) {
  constexpr std::string_view input =
      "[-9223372036854775808,9223372036854775807,9223372036854775808,"
      "9999999999999999999,10000000000000000000,18446744073709551615,"
      "18446744073709551616e0,123456789012345678901234567890e0,"
      "1000000000000000000e-18]";
  Dom dom;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(dom, input));
  EXPECT_EQ(dom[0].as<Int64>(), INT64_MIN);
  EXPECT_EQ(dom[1].as<Int64>(), INT64_MAX);
  EXPECT_EQ(dom[2].as<Uint64>(), 9223372036854775808ULL);
  EXPECT_EQ(dom[3].as<Uint64>(), 9999999999999999999ULL);
  EXPECT_EQ(dom[4].as<Uint64>(), 10000000000000000000ULL);
  EXPECT_EQ(dom[5].as<Uint64>(), UINT64_MAX);
  EXPECT_EQ(dom[6].as<Double>(), 0x1p64);
  EXPECT_EQ(dom[7].as<Double>(), 1.2345678901234568e29);
  EXPECT_EQ(dom[8].as<Double>(), 1.0);
}

TEST(GenericDom, SignedIntegerBlocksKeepTheirBoundaries) {
  const std::string values =
      "[-0,0,-1,-123456,-1234567,-12345678,-12345678901234,"
      "-123456789012345,-1234567890123456,-9223372036854775808]";

  for (const bool borrowed : {false, true}) {
    auto read = [borrowed](Dom& doc, std::string& bytes) -> Error {
      return borrowed ? hosq::detail::parse_value<json::Reader<>>(doc, bytes.data(), bytes.size())
                      : hosq::detail::parse_value<json::Reader<>>(doc, std::string_view(bytes));
    };
    auto input = values;
    Dom actual;
    ASSERT_FALSE(read(actual, input));
    ASSERT_EQ(actual.size(), 10u);
    EXPECT_EQ(actual[0].as<Int64>(), 0);
    EXPECT_EQ(actual[8].as<Int64>(), -1234567890123456LL);
    EXPECT_EQ(actual[9].as<Int64>(), std::numeric_limits<std::int64_t>::min());
    for (std::string invalid :
         {"[1,-,23456789]", "[1,-01,23456789]", "[1,-0000000,23456789]", "[1,+1,23456789]"}) {
      Dom rejected;
      EXPECT_TRUE(read(rejected, invalid)) << invalid;
    }
  }
}

TEST(GenericDom, CompactNodeOffsetsAndTailDistances) {
  using Node = hosq::detail::DomNode;
  constexpr auto offset = (std::uint64_t{1} << 42) + 17;
  constexpr auto binary = Node::leaf(Binary, 0xff, 123, UINT32_MAX, offset);
  EXPECT_EQ(binary.offset(), offset);
  EXPECT_EQ(binary.count, UINT32_MAX);
  EXPECT_EQ(binary.next_sibling, 123U);
  EXPECT_EQ(binary.aux, 0xff);
  Node array{.kind = Array};
  array.set_children(9, 9 + Node::far_child - 1);
  EXPECT_EQ(array.tail_distance(), Node::far_child - 1);
  array.set_children(9, 9 + Node::far_child + 1);
  EXPECT_EQ(array.tail_distance(), Node::far_child);
}

TEST(GenericDom, AppendAndEraseAcrossLargeChildDistance) {
  auto doc = Dom::array();
  for (int i = 0; i < 65539; ++i) doc.push_back(i);
  ASSERT_TRUE(doc.erase(65538));
  ASSERT_TRUE(doc.erase(0));
  doc.push_back("tail");
  doc.compact();
  ASSERT_EQ(doc.size(), 65538U);
  EXPECT_EQ(doc[0].as<Int64>(), 1);
  EXPECT_EQ(doc[65536].as<Int64>(), 65537);
  EXPECT_EQ(doc[65537].as<String>(), "tail");
}

TEST(GenericDom, MutableAndConstLookupsFollowEditsToNestedSiblings) {
  auto doc = Dom::object();
  auto pending = doc["group"]["items"];
  doc["group"]["name"] = "keep";
  pending.emplace_object()["id"] = 1;
  doc["group"]["items"].emplace_array().push_back(2);
  auto items = doc["group"].ensure_array("items");
  ASSERT_EQ(items.size(), 2u);
  EXPECT_EQ(doc.view()["group"]["items"][1][0].as<Int64>(), 2);
  ASSERT_TRUE(items.erase(1));
  EXPECT_EQ(items[0]["id"].as<Int64>(), 1);
  ASSERT_TRUE(doc["group"].erase("name"));
  ASSERT_TRUE(items.erase(0));
  items.emplace_array().push_back(3);
  doc["group"].ensure_object("last")["id"] = 4;
  ASSERT_TRUE(doc["group"].erase("last"));
  doc["group"]["tail"] = 5;
  doc.compact();
  EXPECT_EQ(doc.view()["group"]["items"][0][0].as<Int64>(), 3);
  EXPECT_EQ(doc["group"]["tail"].as<Int64>(), 5);
  EXPECT_FALSE(doc["group"].contains("last"));
}

TEST(GenericDom, FullWidthPayloadsSurviveGrowthAndMutation) {
  Dom doc = Dom::array();
  for (int i = 0; i < 32; ++i) {
    doc.push_back(UINT64_MAX);
    doc.push_back(INT64_MIN);
    doc.push_back(-0x1.23456789abcdep+30);
  }
  ASSERT_TRUE(doc.erase(0));
  doc.push_back(UINT64_MAX);
  Dom copy(doc.view());
  for (std::size_t i = 0; i < copy.size(); i += 3) {
    EXPECT_EQ(copy[i].as<Int64>(), INT64_MIN);
    EXPECT_EQ(copy[i + 1].as<Double>(), -0x1.23456789abcdep+30);
    const auto value = copy[i + 2].view();
    EXPECT_EQ(value, UINT64_MAX);
    EXPECT_TRUE(value.is<std::uint64_t>());
    EXPECT_FALSE(value.as<std::int64_t>().has_value());
  }
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(copy);
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(copy);
}

TEST(GenericDom, JsonMixedNumericArraysResumeAfterTypeChange) {
  constexpr std::string_view input =
      R"([[1,2,{"x":3},4],[1.25,2.5,[],false],[],[0,1,2,3,4,5,6,7,8,9],)"
      R"([9,8,7,6,{"x":5}],[1,2,3,4,56],[0,1,2,3,-4],)"
      R"([12345,123456,12345678901234,-1234567890123456789]])";
  Dom dom;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(dom, input));
  std::string out;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(dom, out));
  EXPECT_EQ(out, input);
  dom[0][2] = 42;
  out.clear();
  ASSERT_FALSE(hosq::dump<json::Writer<>>(dom, out));
  EXPECT_TRUE(out.starts_with("[[1,2,42,4],"));
  for (const auto* invalid : {"[1,]", "[1,02]", "[[0],]", "[1, 2,,3]", "[0,1,2,3,]", "[0,1,2,3,",
                              "[0,1,2,:,4]", "[0,1,/,3,4]", "[0,1,2,3,04]"}) {
    Dom rejected;
    EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(rejected, invalid));
  }
}

TEST(GenericDom, JsonFractionLengthsAndArrayBoundaries) {
  struct Numbers {
    Entry<Key<"rows">, cursor_test::List<cursor_test::List<types::Float64>>> rows;
  };

  constexpr std::string_view input =
      R"({"rows":[[],[0.1],[12.34,-0.005],[1.0001,0.00001,123.456789,)"
      R"(0.1234567,1234567.12345678,0.123456789,1.23e-4,0.125],)"
      R"([-0.000000,999.999999,1.123456e2,1.123456E-2,1000.123456],)"
      R"([0.1234567890123456,-12.56789012345678901,0.9999999999999999999,)"
      R"(12345678901.23456789,0.1234567890123456789012345,1.23456789e-22]]})";
  Numbers typed;

  Dom dom;

  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(typed, input));
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(dom, input));
  ASSERT_EQ(dom["rows"].size(), typed.rows->size());
  for (std::size_t i = 0; i < typed.rows->size(); ++i) {
    const auto& row = (*typed.rows)[i];
    ASSERT_EQ(dom["rows"][i].size(), row.size());
    for (std::size_t j = 0; j < row.size(); ++j) {
      EXPECT_EQ(dom["rows"][i][j].as<Double>(), row[j]);
    }
  }
}

TEST(GenericDom, CompactStringBoundariesAndFreshParseFailures) {
  for (int n : {0, 15, 16, 17, 31, 32, 33, 96}) {
    const std::string key(n, 'k');
    const auto prefix = "{\"" + key + "\":\"" + key;
    for (const auto* suffix : {"\"}", "\\n\"}", "日本語\"}"}) {
      Dom doc;
      const auto input = prefix + suffix;
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
      const std::string_view tail(suffix);
      EXPECT_EQ(doc[key].as<String>(), key + (tail.starts_with("\\n")      ? "\n"
                                              : tail.starts_with("日本語") ? "日本語"
                                                                           : ""));
    }
    for (const auto& input : {prefix, prefix + "\x80\"}", prefix + "\",\"" + key + "\":0}"}) {
      Dom fresh, existing{16};
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(existing, "[42]"));
      const auto error =
          hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
              fresh, input);
      const auto staged =
          hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
              existing, input);
      ASSERT_TRUE(error);
      EXPECT_EQ(error.code, staged.code);
      EXPECT_EQ(error.offset, staged.offset);
      EXPECT_TRUE(fresh.empty());
      EXPECT_EQ(existing.view()[0], 42);
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(fresh, "[0]"));
    }
  }
}

TEST(GenericDom, RepeatedIntegerFieldsWithMixedIndentation) {
  for (int spaces : {7, 8, 9, 10, 11, 16}) {
    const auto prefix =
        std::string("[{\"q\":2,\"v\":0},\n") + std::string(spaces, ' ') + "{\n\t\"q\":";
    for (const auto* number : {"0", "7", "10", "-1", "1.25", "2e3", "01", "9x", ""}) {
      auto input = prefix + number + ",\"v\":3}]";
      Dom doc, borrowed;
      const std::string_view token(number);
      const bool invalid = token.empty() || token == "01" || token == "9x";
      const auto owned = hosq::detail::parse_value<json::Reader<>>(doc, input);
      const auto in_place =
          hosq::detail::parse_value<json::Reader<>>(borrowed, input.data(), input.size());
      ASSERT_EQ(owned.has_error(), invalid);
      ASSERT_EQ(in_place.has_error(), invalid);
      if (!invalid) {
        EXPECT_EQ(doc[1]["v"].as<Int64>(), 3);
        EXPECT_EQ(borrowed, doc);
      }
    }
  }
}

TEST(GenericDom, RecurringJsonKeysKeepScalarAndDuplicateSemantics) {
  std::string prefix = R"({"rows":[)";
  for (unsigned i = 0; i < 2048; ++i) {
    // Same leading bytes, different field lengths and a changing value type.
    prefix += i < 1024 ? R"({"name":"text","names":2,"name_longest":true},)"
                       : R"({"name":null,"names":3,"name_longest":false},)";
  }
  const auto input = prefix + R"({"names":4,"extra":[5],"name":"last"}]})";

  for (const bool borrow : {false, true}) {
    std::string buffer(input);
    Dom doc;
    const auto parse = [borrow](Dom& target, std::string& bytes) -> Error {
      return borrow ? hosq::detail::parse_value<
                          json::Reader<json::ParseOption().check_duplication(true)>>(
                          target, bytes.data(), bytes.size())
                    : hosq::detail::parse_value<
                          json::Reader<json::ParseOption().check_duplication(true)>>(
                          target, std::string_view(bytes));
    };
    ASSERT_FALSE(parse(doc, buffer));
    EXPECT_EQ(doc["rows"][1024]["names"].as<Int64>(), 3);
    EXPECT_EQ(doc["rows"][2048]["extra"][0].as<Int64>(), 5);
    doc["rows"][2048]["name"] = "changed";
    EXPECT_EQ(doc["rows"][2048]["name"].as<String>(), "changed");
    for (const auto* tail : {R"({"name":1,"name":2}]})", R"({"name":1,"\u006eame":2}]})",
                             R"({"name":01}]})", R"({"name":tru}]})"}) {
      auto invalid = prefix + tail;
      Dom rejected;
      EXPECT_TRUE(parse(rejected, invalid)) << tail;
    }
  }
}

TEST(GenericDom, RepeatedScalarRecordsCanChangeMidArray) {
  std::string input = "[";
  constexpr std::string_view row =
      R"({"station":98765432,"lat":-12.34567,"note":"東京","ok":true,"extra":null},)";
  for (int i = 0; i < 1300; ++i) input += row;
  // Bail out after several matching members and resume at the original '{'.
  input += R"({"station":0,"lat":-0.0,"note":"line\nend","extra":[3],"ok":false},)"
           R"({"station":18446744073709551615,"lat":4.5e-2,"note":null,"ok":false,"extra":null},)";
  for (int i = 0; i < 100; ++i) input += row;
  input.back() = ']';

  for (bool borrow : {false, true}) {
    std::string buffer(input);
    Dom doc;
    const auto error =
        borrow ? hosq::detail::parse_value<json::Reader<>>(doc, buffer.data(), buffer.size())
               : hosq::detail::parse_value<json::Reader<>>(doc, std::string_view(buffer));
    ASSERT_FALSE(error);

    EXPECT_EQ(doc[1300]["note"].as<String>(), "line\nend");
    doc[1299]["station"] = 42;
    EXPECT_EQ(doc[1299]["station"].as<Int64>(), 42);
    doc.compact();
    EXPECT_EQ(doc[1301]["station"].as<Uint64>(), UINT64_MAX);
  }
}

TEST(GenericDom, RepeatedConstantsStillCheckEveryValueAndDelimiter) {
  // Eight two-load keys and eight constant integers exercise a full literal
  // pool.
  constexpr std::string_view numbers =
      R"({"long_key_0":-1234567,"long_key_1":2,"long_key_2":-3,"long_key_3":4,"long_key_4":5,"long_key_5":6,"long_key_6":7,"long_key_7":8})";
  constexpr std::string_view text = R"({"label":"東京","empty":"","code":"ABC","delta":-12})";
  for (auto row : {numbers, text}) {
    std::string input = "[";
    for (unsigned i = 0; i < 1800; ++i) {
      if (i) input += ',';
      input += row;
    }
    input += ']';
    const auto start = 1 + 71 * (row.size() + 1);
    const auto value = start + row.rfind(':') + 1;
    for (const bool borrowed : {false, true}) {
      auto read = [borrowed](Dom& doc, std::string& bytes) -> Error {
        return borrowed ? hosq::detail::parse_value<json::Reader<>>(doc, bytes.data(), bytes.size())
                        : hosq::detail::parse_value<json::Reader<>>(doc, std::string_view(bytes));
      };
      for (auto suffix : {"", "0", "0.5"}) {
        auto bytes = input;
        bytes.insert(start + row.size() - 1, suffix);
        if (row == text) bytes.replace(start + row.find("ABC"), 3, "xyz");
        Dom actual;
        ASSERT_FALSE(read(actual, bytes));
        EXPECT_EQ(actual.size(), 1800u);
        if (row == text) {
          EXPECT_EQ(actual[71]["code"].as<String>(), "xyz");
        }
      }
      for (auto bad : {value, start + row.size() - 1}) {
        auto bytes = input;
        bytes[bad] = '!';
        Dom rejected;
        EXPECT_TRUE(read(rejected, bytes));
      }
    }
  }
}

TEST(GenericDom, RepeatedStringArraysValidateEachRowAndEditedSibling) {
  const std::string row =
      R"({"id":17,"list":[)" +
      std::string(R"("A001","B002","C003","D004","A001","B002","C003","D004",)") +
      R"("A001","B002","C003","D004","A001","B002","C003","D004"]})";
  std::string input = "[";
  for (unsigned i = 0; i < 1150; ++i) {
    if (i) input += ',';
    input += row;
  }
  input += ']';
  const auto offset = 80 * (row.size() + 1) + 1 + row.find("C003");
  for (const bool borrow : {false, true}) {
    auto parse_doc = [borrow](Dom& doc, std::string& wire) -> Error {
      return borrow ? hosq::detail::parse_value<json::Reader<>>(doc, wire.data(), wire.size())
                    : hosq::detail::parse_value<json::Reader<>>(doc, std::string_view(wire));
    };
    for (const auto value : {"C003", "東京", R"(x\ny)", R"(a","b)"}) {
      std::string wire = input;
      wire.replace(offset, 4, value);
      const auto expected = wire;
      Dom doc;
      ASSERT_FALSE(parse_doc(doc, wire));
      std::string out;
      ASSERT_FALSE(dump<json::Writer<>>(doc, out));
      EXPECT_EQ(out, expected);
      doc[40]["list"][8] = "new\tvalue";
      out.clear();
      ASSERT_FALSE(dump<json::Writer<>>(doc, out));
      Dom copy;
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(copy, out));
      EXPECT_EQ(copy, doc);
    }
    for (char bad : {'"', '\x01', static_cast<char>(0x80)}) {
      auto wire = input;
      wire[offset] = bad;
      Dom doc;
      EXPECT_TRUE(parse_doc(doc, wire));
    }
  }
}

TEST(GenericDom, PredictedKeyOrderCanChangeAndDuplicate) {
  std::string wire = "[";
  for (unsigned i = 0; i < 3000; ++i) {
    wire += R"({"key)" + std::to_string(i % 12) + R"(":1,"value":2,"tag":"abc"},)";
  }
  auto input = wire + R"({"tag":"x","value":7,"other":0}])";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
  EXPECT_EQ(doc[3000]["value"].as<Int64>(), 7);
  for (auto tail : {R"({"tag":1,"value":2,"tag":3}])", R"({"value":1,"value":2,"tag":3}])",
                    R"({"v\u0061lue":1,"value":2}])"}) {
    Dom invalid;
    auto bad = wire + tail;
    bad.append(64, ' ');
    EXPECT_TRUE(
        (hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
            invalid, bad)));
  }
}

TEST(GenericDom, PermutedScalarRecordsPreserveWireOrderAndRejectDuplicates) {
  std::array<std::string_view, 6> fields{R"("id":123)",          R"("id_more":456)",
                                         R"("latitude":12.345)", R"("name":"Tokyo")",
                                         R"("n":null)",          R"("ok":true)"};
  // Reproduce the same permutations on every run.
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937 rng(23);
  std::string prefix = "[";
  for (unsigned i = 0; i < 1600; ++i) {
    std::shuffle(fields.begin(), fields.end(), rng);
    prefix += '{';
    for (auto field : fields) {
      prefix += field;
      prefix += ',';
    }
    prefix.back() = '}';
    prefix += ',';
  }
  const auto input =
      prefix + R"({"ok":true,"latitude":12.345,"name":"a,}\"b","id_more":456,"n":null,"id":123},)"
               R"({"id":123,"ok":false},{"new":[1,2]}])";

  for (bool borrow : {false, true}) {
    const auto parse = [borrow](Dom& doc, std::string& buffer) -> Error {
      return borrow ? hosq::detail::parse_value<
                          json::Reader<json::ParseOption().check_duplication(true)>>(
                          doc, buffer.data(), buffer.size())
                    : hosq::detail::parse_value<
                          json::Reader<json::ParseOption().check_duplication(true)>>(
                          doc, std::string_view(buffer));
    };
    auto buffer = input;
    Dom doc;
    ASSERT_FALSE(parse(doc, buffer));
    std::string actual;
    ASSERT_FALSE(hosq::dump<json::Writer<>>(doc, actual));
    EXPECT_EQ(actual, input);
    for (auto tail : {R"({"ok":true,"latitude":12.345,"name":"x","id":2,"n":null,"id":3}])",
                      R"({"id":2,"\u0069d":3}])", R"({"n":null,"ok":truex}])"}) {
      auto invalid = prefix + tail;
      invalid.append(64,
                     ' ');  // Exercise the full-width scan on the last object.
      Dom invalid_doc;
      EXPECT_TRUE(parse(invalid_doc, invalid)) << tail;
    }
  }
}

TEST(GenericDom, ChangingScalarRecordsKeepUnknownKeysAndRejectDuplicates) {
  std::string prefix = "[";
  for (int row = 0; row < 2048; ++row) {
    prefix += row % 2 == 0 ? R"({"city":"London","same1":1,"same2":2,"zone":3},)"
                           : R"({"zone":null,"same2":4,"city":"Tokyo","active":false},)";
  }
  for (const bool borrowed : {false, true}) {
    auto read = [borrowed](Dom& doc, std::string& wire) -> Error {
      return borrowed ? hosq::detail::parse_value<
                            json::Reader<json::ParseOption().check_duplication(true)>>(
                            doc, wire.data(), wire.size())
                      : hosq::detail::parse_value<
                            json::Reader<json::ParseOption().check_duplication(true)>>(
                            doc, std::string_view(wire));
    };
    auto wire = prefix + R"({"same1":2,"unknown":"a\nb","more":[1]}])";
    Dom doc;
    ASSERT_FALSE(read(doc, wire));
    EXPECT_EQ(doc[2048]["unknown"].as<String>(), "a\nb");
    EXPECT_EQ(doc[2048]["more"][0].as<Int64>(), 1);
    for (const auto tail : {R"({"same1":1,"same2":2,"same1":3}])", R"({"unknown":1,"unknown":2}])",
                            R"({"city":1,"\u0063ity":2}])"}) {
      auto invalid = prefix + tail;
      invalid.append(32, ' ');
      Dom rejected;
      EXPECT_TRUE(read(rejected, invalid)) << tail;
    }
  }
}

TEST(GenericDom, LongStringRecordsKeepValidationAfterKeyReordering) {
  const std::string text = std::string(4096, 'a') + "東京,}]";
  const auto prefix =
      R"([{"s":")" + text + R"(","v":[1,2]},)" + R"({"v":[],"s":")" + text + R"("},)";
  for (bool borrow : {false, true}) {
    auto read = [borrow](Dom& doc, std::string& input) -> Error {
      return borrow ? hosq::detail::parse_value<
                          json::Reader<json::ParseOption().check_duplication(true)>>(
                          doc, input.data(), input.size())
                    : hosq::detail::parse_value<
                          json::Reader<json::ParseOption().check_duplication(true)>>(
                          doc, std::string_view(input));
    };
    auto input = prefix + R"({"s":"end","v":[3]}])";
    Dom doc;
    ASSERT_FALSE(read(doc, input));
    EXPECT_EQ(doc[doc.size() - 1]["v"][0].as<Int64>(), 3);
    for (auto bad :
         {prefix + R"({"s":"x","s":"y"}])", prefix + R"({"v":[3],"s":")" + text + "\\uD800\"}]",
          prefix + R"({"v":[3],"s":")" + text + "\x80\"}]"}) {
      Dom rejected;
      EXPECT_TRUE(read(rejected, bad));
    }
  }
}

TEST(GenericDom, PermutedMixedRecordsConsumeValuesInWireOrder) {
  // The two id keys collide in the prefix bucket. The string contains both
  // object and array delimiters, and the arrays change length between rows.
  const std::string compact = R"([{"id":1,"id_more":[1,2],"s":"a","v":[1.25]},)"
                              R"({"v":[],"s":"x,}]","id_more":[3],"id":2},)"
                              R"({"id_more":[4,5,6],"v":[-2.75,0.5],"s":"b,]}","id":3},)";
  // Alternating field widths send a stale lookahead into a string or array.
  // Both id keys also share a bucket, so a hint cannot decide key identity.
  const std::string varying =
      R"({"v":[1.0],"id":17,"s":"some text ending in id_more","id_more":[]},)"
      R"({"s":"x","id_more":[1,2,3,4,5,6,7,8],"v":[],"id":1777777},)";
  for (const bool borrowed : {false, true}) {
    auto input = compact + varying + varying + R"({"s":"end","v":[8.0],"id":4,"id_more":[7]}])";
    Dom doc;
    auto read = [borrowed](Dom& out, std::string& bytes) -> Error {
      return borrowed ? hosq::detail::parse_value<
                            json::Reader<json::ParseOption().check_duplication(true)>>(
                            out, bytes.data(), bytes.size())
                      : hosq::detail::parse_value<
                            json::Reader<json::ParseOption().check_duplication(true)>>(
                            out, std::string_view(bytes));
    };
    ASSERT_FALSE(read(doc, input));
    EXPECT_EQ(doc[1]["s"].as<String>(), "x,}]");
    EXPECT_EQ(doc[2]["id_more"][2].as<Int64>(), 6);
    EXPECT_EQ(doc[7]["id"].as<Int64>(), 4);
    for (const auto tail : {R"({"v":[1.0],"id_more":[2],"id":3,"id":4}])",
                            R"({"v":[1.0],"id_more":[2,],"id":3,"s":"x"}])"}) {
      auto invalid = compact + varying + varying + tail;
      invalid.append(32, ' ');
      Dom rejected;
      EXPECT_TRUE(read(rejected, invalid));
    }
  }
}

TEST(GenericDom, JsonShortDecimalArraysKeepSignedZero) {
  constexpr std::string_view input =
      R"({"rows":[[-0.000000,999.999999],[-0.1],[0.01,12.123,123.1234,-45.12345],)"
      R"([1.2,2.3,3.4,4.5,5.6],[9.99,2e-8],[1.1, 2.2],[3.3,{"k":4}]],"tail":true})";

  for (const bool borrow : {false, true}) {
    std::string buffer(input);
    Dom doc;
    const auto error =
        borrow ? hosq::detail::parse_value<json::FastReader<>>(doc, buffer.data(), buffer.size())
               : hosq::detail::parse_value<json::FastReader<>>(doc, input);
    ASSERT_FALSE(error);

    const auto zero = doc["rows"][0][0].as<Double>();
    ASSERT_TRUE(zero.has_value());
    EXPECT_TRUE(std::signbit(*zero));
    EXPECT_EQ(doc["rows"][4][1].as<Double>(), 2e-8);
    EXPECT_EQ(doc["rows"][6][1]["k"].as<Int64>(), 4);
  }
  for (std::string invalid : {"[[0.123456,]]", "[[1.23456,02.5],123456]", "[[0.1,2.],123456]",
                              "[[1.2,3.456789x],123456]"}) {
    Dom doc;
    EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(doc, invalid.data(), invalid.size()));
    EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(doc, std::string_view(invalid)));
  }
}

TEST(GenericDom, RepeatedRecordsAndLongDecimalsKeepBinary64Precision) {
  struct Case {
    std::string input;
    double expected;
  };

  for (const auto& [input, expected] :
       {Case{.input = "[1844.6744073799999999,-1844.6744073709551616]",
             .expected = -1844.6744073709551616},
        Case{.input = R"([{"n":1.125},{"n":98765432101234.12345678}])",
             .expected = 98765432101234.12345678},
        Case{.input = R"([{"n":null,"tags":[0]},{"n":12345678.125,"tags":[1]}])",
             .expected = 12345678.125}}) {
    Dom owned, borrowed;
    std::string buffer(input);
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(owned, input));
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(borrowed, buffer.data(), buffer.size()));
    EXPECT_EQ(owned, borrowed);
    auto value = owned[1].is<Object>() ? owned[1]["n"] : owned[1];
    EXPECT_EQ(value.as<Double>(), expected);
  }
}

TEST(GenericDom, CompactRowsResumeAfterLongDecimalsAndEscapedCodes) {
  const std::string rows = R"([{"id":"abcd","v":1.5},{"id":"xyz!","v":-122.251953125},)"
                           R"({"id":"a\"b","v":1.2345678901234567},{"v":2.5e-10,"id":"東!"},)"
                           R"({"id":"tail","v":3.0},{"id":null,"v":42}])";
  const std::string arrays = R"([{"a":["abcd","efgh"]},{"a":["a\\b","éxy","wxyz",""]},)"
                             R"({"a":["\nxy","ab\t","last"]}])";
  for (const auto& input : {rows, arrays}) {
    for (bool borrow : {false, true}) {
      auto wire = input;
      Dom actual;
      const auto error =
          borrow ? hosq::detail::parse_value<json::Reader<>>(actual, wire.data(), wire.size())
                 : hosq::detail::parse_value<json::Reader<>>(actual, std::string_view(wire));
      ASSERT_FALSE(error) << error.detail;
      if (input == rows) {
        EXPECT_EQ(actual[2]["id"].as<String>(), "a\"b");
        EXPECT_EQ(actual[5]["v"].as<Int64>(), 42);
      } else {
        EXPECT_EQ(actual[2]["a"][2].as<String>(), "last");
      }
    }
  }
}

TEST(GenericDom, NestedScalarRowsShareWhitespaceAndFallbackRules) {
  for (unsigned spaces : {0u, 1u, 7u, 8u, 9u, 16u}) {
    const auto indent = "\r\n" + std::string(spaces, ' ') + "\t";
    const auto row = R"({"id":"A001","v":1.25})";
    const auto prefix =
        std::string(R"([{"items":[)") + row + "]},{" + indent + R"("items":[)" + row + "," + indent;
    for (auto [tail, invalid] : {std::pair{R"({"id":"B002","v":-122.251953125}]}])", false},
                                 std::pair{R"({"id":"B002","v":null}]}])", false},
                                 std::pair{R"({"id":"B002","id":"B003"}]}])", false},
                                 std::pair{R"({"id":"B002","v":1.2e+}]}])", true}}) {
      const auto input = prefix + tail;

      for (bool borrow : {false, true}) {
        auto wire = input;
        Dom actual;
        const auto err =
            borrow ? hosq::detail::parse_value<json::Reader<>>(actual, wire.data(), wire.size())
                   : hosq::detail::parse_value<json::Reader<>>(actual, std::string_view(wire));
        ASSERT_EQ(err.has_error(), invalid) << input;

        if (!err) {
          EXPECT_EQ(actual[1]["items"][1]["id"].as<String>(), "B002");
        }
      }
    }
  }
}

TEST(GenericDom, RecordFallbackPreservesMalformedInputErrors) {
  struct Case {
    std::string input;
    ErrorCode code;
    std::size_t offset;
  };

  for (const auto& [input, code, offset] :
       {Case{.input = R"([{"x":1.0},{"x":0.123456789,"x":2.0}])",
             .code = ErrorCode::duplicate_member,
             .offset = 29},
        Case{.input = R"([{"x":1.0},{"x":0.123456789e+},{"x":3.5}])",
             .code = ErrorCode::invalid_number,
             .offset = 16},
        Case{.input = R"([{"x":["test"]},{"x":["a\qb","more"]}])",
             .code = ErrorCode::invalid_escape,
             .offset = 23},
        Case{.input = "[{\"x\":[\"test\"]},{\"x\":[\"a\x01"
                      "bc\",\"more\"]}]",
             .code = ErrorCode::invalid_escape,
             .offset = 23}}) {
    for (bool borrow : {false, true}) {
      auto wire = input;
      auto actual = Dom::null();
      const auto error =
          borrow
              ? hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
                    actual, wire.data(), wire.size())
              : hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
                    actual, std::string_view(wire));
      ASSERT_TRUE(error);
      EXPECT_EQ(error.code, code);
      EXPECT_EQ(error.offset, offset);
      EXPECT_TRUE(actual.is<Null>());
    }
  }
}

TEST(GenericDom, SparseInputEstimateStillAllowsDenseTails) {
  std::string wire = "[\"" + std::string(2048, 'x') + "\"";
  for (int i = 0; i < 33000; ++i) wire += ",0";
  wire += "]";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, wire));
  ASSERT_EQ(doc.size(), 33001u);
  EXPECT_EQ(doc.view()[0], std::string(2048, 'x'));
  EXPECT_EQ(doc.view()[33000], 0);
  std::string out;
  ASSERT_FALSE(dump<json::Writer<>>(doc, out));
  EXPECT_EQ(out, wire);
  wire.back() = '}';
  EXPECT_TRUE(hosq::detail::parse_value<json::Reader<>>(doc, wire));
  EXPECT_EQ(doc.size(), 33001u);
}

TEST(GenericDom, ShortCodeWriterResumesAtEditedSiblings) {
  using Writer = json::Writer<>;
  for (int n : {2, 3, 4, 14, 204, 1024}) {
    std::string input = R"(["A000")";
    for (int i = 1; i < n; ++i) input += R"(,"B123")";
    input += "]";
    Dom doc;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
    auto check = [&](const Dom& value) -> void {
      std::string out;
      ASSERT_FALSE(dump<Writer>(value, out));
      Dom copy;
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(copy, out));
      EXPECT_EQ(copy, value);
    };
    std::string exact;
    ASSERT_FALSE(dump<Writer>(doc, exact));
    EXPECT_EQ(exact, input);
    doc[n / 2] = "a\"bc";
    check(doc);
    ASSERT_TRUE(doc.erase(1));
    doc.push_back("abcd");
    check(doc);
    doc.compact();
    check(doc);
  }
  Dom mixed;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(
      mixed, R"([["AAAA","BBBB",0,["ABCD","EFGH","IJKL"]],"end"])"));
  std::string out;
  ASSERT_FALSE(dump<Writer>(mixed, out));
  EXPECT_EQ(out, R"([["AAAA","BBBB",0,["ABCD","EFGH","IJKL"]],"end"])");
}

TEST(GenericDom, BinaryFractionsMatchOrdinaryDecimalFormatting) {
  auto doc = Dom::object();
  auto check = [&](double number) -> void {
    doc["v"] = number;
    std::string out;
    ASSERT_FALSE(dump<json::Writer<>>(doc, out));
    std::array<char, 64> digits{};
    const auto result =
        ::hosq::detail::format_real(digits.data(), digits.data() + digits.size(), number);
    ASSERT_EQ(result.ec, std::errc{});
    EXPECT_EQ(out, R"({"v":)" + std::string(digits.data(), result.ptr) + "}");
  };
  for (int i = 0; i < 1024; ++i) {
    const double part = i / 1024.0;
    check(1 + part);
    check(-9999 - part);
    check(std::nextafter(37 + part, 38.0));
  }
  for (double value : {-0.0, 0.5, -122.25, 10000.5, 1e300}) check(value);
}

TEST(GenericDom, ChangingKeysKeepDuplicatesAndIntegerBoundariesChecked) {
  std::string prefix = "[";
  for (unsigned row = 0; row < 2048; ++row) {
    prefix += "{";
    for (unsigned i = 0; i < 5; ++i) {
      if (i) prefix += ',';
      prefix += "\"key" + std::to_string((row + i) % 12) + "\":" + std::to_string(row + i);
    }
    prefix += "},";
  }
  for (auto [tail, invalid] : {std::pair{R"({"key10":999,"key1":1000,"new0":123}])", false},
                               std::pair{R"({"key10":1,"key1":123,"key10":2}])", false},
                               std::pair{R"({"new0":123,"new0":999}])", false},
                               std::pair{R"({"key1":123,"key\u0031":456}])", false},
                               std::pair{R"({"key1":123/,"key2":456}])", true}}) {
    const auto input = prefix + tail + std::string(32, ' ');
    Dom doc;
    const auto actual = hosq::detail::parse_value<json::Reader<>>(doc, input);
    ASSERT_EQ(actual.has_error(), invalid) << tail;
  }
}

TEST(GenericDom, ChangingRowsCheckEveryDigitAndSeparator) {
  std::string input = "[";
  for (int i = 0; i < 2400; ++i) {
    input += "{\"key" + std::to_string(i % 12) + R"(":1234,"value":5678,"tag":"abc"},)";
  }
  input += R"({"key0":9999,"value":1000,"tag":"xyz"}])";
  const auto pos = input.find("1234", input.size() / 2);
  ASSERT_NE(pos, std::string::npos);
  for (bool borrow : {false, true}) {
    auto read = [borrow](Dom& doc, std::string& wire) -> Error {
      return borrow ? hosq::detail::parse_value<json::Reader<>>(doc, wire.data(), wire.size())
                    : hosq::detail::parse_value<json::Reader<>>(doc, wire);
    };
    for (auto token : {"1000", "9999", "1.25", "1e03", "-123", "123 "}) {
      auto wire = input;
      wire.replace(pos, 4, token);
      Dom doc;
      ASSERT_FALSE(read(doc, wire));
      EXPECT_EQ(doc[doc.size() - 1]["key0"].as<Int64>(), 9999);
    }
    for (auto token : {"0123", "1a23", "12:4", "123/", "1234x"}) {
      auto wire = input;
      wire.replace(pos, 4, token);
      Dom doc;
      EXPECT_TRUE(read(doc, wire)) << token;
    }
  }
}

TEST(GenericDom, PlainStringCopiesRespectArenaAndOutputBounds) {
  for (const auto width : {15, 16, 17, 27, 31, 32, 33}) {
    const std::string text(width, 'x');
    const auto input =
        "{\"" + text + "\":[\"" + text + "\",\"" + text + R"("],"tail":")" + text + "\"}";
    Dom doc;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
    std::string out;
    ASSERT_FALSE(dump<json::Writer<>>(doc, out));
    EXPECT_EQ(out, input);
    doc["tail"] = std::string(512, '\n');
    ASSERT_FALSE(dump<json::Writer<>>(doc, out));
    ASSERT_TRUE(out.starts_with(input));
    Dom roundtrip;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(
        roundtrip, std::string_view(out).substr(input.size())));
    EXPECT_EQ(roundtrip, doc);
  }
}

TEST(GenericDom, FlatStringMapsCheckSpansAndDuplicateKeys) {
  const auto entries = [](unsigned n, std::string_view last) -> std::string {
    std::string json = "{";
    for (unsigned i = 0; i < n; ++i) json += "\"entry_" + std::to_string(i) + "\": \"翻訳\",\n    ";
    json += last;
    json += '}';
    return json;
  };
  for (const bool borrowed : {false, true}) {
    const auto check = [&](std::string input, bool valid = true) -> void {
      Dom actual;
      const auto result =
          borrowed ? hosq::detail::parse_value<json::Reader<>>(actual, input.data(), input.size())
                   : hosq::detail::parse_value<json::Reader<>>(actual, std::string_view(input));
      ASSERT_EQ(result.is_ok(), valid);
    };
    const auto dictionary = entries(64, R"("last":"value")");
    check(R"({"lang":"ja","first":)" + dictionary + R"(,"second":)" + dictionary + "}");
    check(R"({"messages":)" + dictionary + R"(,"lang":"ja"})");
    check(R"({"messages":)" + dictionary + R"(,"messages":"duplicate"})");
    for (unsigned n : {8u, 64u, 127u, 128u}) {
      for (auto last :
           {R"("k":"")", R"("k":"x,}y")", R"("k":"a\"b")",
            R"("abcdefghXijklmnop":"a","abcdefghYijklmnop":"b")", R"("k":"日本語")", R"("k":"😀")",
            R"("k":[1,2])", R"("entry_0":"duplicate")", R"("\u0065ntry_0":"x")"})
        check(entries(n, last));
      for (auto last : {R"("k":"x",)", R"("k":"x"x)", R"("k":"unterminated)"})
        check(entries(n, last), false);
    }
    for (auto bad : {"\x80", "\xed\xa0\x80", "\xe0\x80\x80", "\xe3\x81", "\x01"})
      check(entries(16, std::string(R"("k":")") + bad + "\""), false);
  }
}

TEST(GenericDom, LongFractionRoundingBoundaries) {
  // Cross 2^53 and 2^64 in the decimal significand, including a short
  // second digit group after the first eight fractional digits.
  const std::string row =
      R"({"values":[9.007199254740991,9.007199254740992,9.007199254740993,-9.007199254740993,18446744073.709551615,18446744073.709551616,-0.000000000000000,1.234567891234567e-3]})";
  constexpr std::array values{9.007199254740991,
                              9.007199254740992,
                              9.007199254740993,
                              -9.007199254740993,
                              18446744073.709551615,
                              18446744073.709551616,
                              -0.0,
                              1.234567891234567e-3};
  for (const bool borrowed : {false, true}) {
    auto input = "[" + row + "," + row + "," + row + "]";
    Dom doc;
    const auto err = borrowed
                         ? hosq::detail::parse_value<json::Reader<>>(doc, input.data(), input.size())
                         : hosq::detail::parse_value<json::Reader<>>(doc, std::string_view(input));
    ASSERT_FALSE(err) << err.detail;
    for (unsigned i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < values.size(); ++j) {
        auto actual = doc[i]["values"][j].as<Double>();
        ASSERT_TRUE(actual.has_value());
        EXPECT_EQ(std::bit_cast<std::uint64_t>(*actual), std::bit_cast<std::uint64_t>(values[j]));
      }
    }
  }
}

TEST(GenericDom, BorrowedEscapedUtf8AcrossBlockBoundaries) {
  for (std::size_t n = 0; n <= 32; ++n) {
    const auto prefix = std::string(R"({"text":"東\n)") + std::string(n, 'x');
    auto input = prefix + R"(\uD83D\uDE80\\\"西\t終"})";
    Dom borrowed;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(borrowed, input.data(), input.size()));
    EXPECT_EQ(borrowed["text"].as<String>(), "東\n" + std::string(n, 'x') + R"(🚀\"西)" + "\t終");
    for (const char* bad : {"\\uDC00", "\\x", "\xc0\x80", "\x01"}) {
      auto invalid = prefix + bad + R"("})";
      Dom rejected;
      EXPECT_TRUE(
          hosq::detail::parse_value<json::Reader<>>(rejected, invalid.data(), invalid.size()));
    }
  }
}

TEST(GenericDom, EscapedJsonRunsAcrossBlockBoundaries) {
  for (std::size_t pad = 0; pad < 16; ++pad) {
    for (std::size_t slashes = 1; slashes <= 6; ++slashes) {
      const auto text = std::string(32 + pad, 'a') + std::string(slashes, '\\');
      const auto tail = slashes % 2 ? R"("東\u0041)" : R"(東\u0041)";
      auto input = R"([")" + text + tail + R"(","next"])";
      Dom owned, borrowed;
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(owned, std::string_view(input)));
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(borrowed, input.data(), input.size()));
      const auto expected = std::string(32 + pad, 'a') + std::string(slashes / 2, '\\') +
                            (slashes % 2 ? "\"" : "") + "東A";
      EXPECT_EQ(owned[0].as<String>(), expected);
      EXPECT_EQ(borrowed[0].as<String>(), expected);
    }
  }
}

TEST(GenericDom, OwnedJsonKeepsDelBetweenAnEscapeAndPlainText) {
  const std::string input = R"({"text":"\n)" + std::string(1, '\x7f') + R"(xyz"})";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
  EXPECT_EQ(doc["text"].as<String>(), "\n\x7fxyz");
}

TEST(GenericDom, JsonDecimalRoundTripAndMutation) {
  constexpr std::string_view input = R"([0.00001,-0.0,0.001,-0.001001,1.0,1.20,12.3456,-123.45678,)"
                                     R"(1000.000000,4293.999999,4294.999999,1.2345678,12.3456e-4])";
  Dom fast;

  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(fast, input));

  Dom copy(fast.view());
  EXPECT_EQ(copy[6].as<Double>(), 12.3456);
  copy[6] = -23.875;
  std::string changed;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(Dom(copy[6].view()), changed));
  EXPECT_EQ(changed, "-23.875");
}

TEST(GenericDom, JsonShortStringBoundaries) {
  for (std::size_t length = 0; length <= 16; ++length) {
    const std::string prefix(length, 'x');
    const auto key = prefix + R"(\u0022)";
    const auto value = prefix + R"(\\)" + "東";
    Dom doc;
    ASSERT_FALSE(
        hosq::detail::parse_value<json::FastReader<>>(doc, "{\"" + key + "\":\"" + value + "\"}"));
    EXPECT_EQ(doc[prefix + "\""].as<String>(), prefix + "\\東");
    for (const auto byte : {'\x00', '\x1f', '\x80', '\xff'}) {
      Dom invalid;
      EXPECT_TRUE(
          hosq::detail::parse_value<json::FastReader<>>(invalid, "[\"" + prefix + byte + "\"]"))
          << length;
    }
  }
}

TEST(GenericDom, JsonControlAndUtf8Boundaries) {
  Dom dom;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(
      dom, "[\"a\x7f\",\"\\t\x7f\",\"東 京\",\"0123456789abcdef\x7f\"]"));
  std::string out;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(dom, out));
  EXPECT_EQ(out, R"(["a\u007f","\t\u007f","東 京","0123456789abcdef\u007f"])");
  Dom invalid;
  EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(invalid, "[\"\xc3\x28\"]"));
}

TEST(GenericDom, Utf8AcrossJsonBlockBoundaries) {
  for (std::size_t offset = 12; offset <= 195; ++offset) {
    const auto prefix = std::string("東京") + std::string(offset - 6, 'x');
    const auto suffix = std::string(160, 'y');
    const auto text = prefix + "🌏" + suffix;
    Dom valid;
    ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(valid, "[\"" + text + "\"]"));
    EXPECT_EQ(valid[0].as<String>(), text);
    for (const auto* invalid :
         {"\xc3\x28", "\xe0\x80\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xf0\x9f\x8c", "\x80"}) {
      Dom rejected;
      EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(
          rejected, "[\"" + prefix + invalid + suffix + "\"]"))
          << offset;
    }
  }
}

TEST(GenericDom, LongUtf8StringEndsAndEscapesWithinScanBlock) {
  for (std::size_t offset = 0; offset < 64; ++offset) {
    const auto text = std::string("東京") + std::string(256 + offset, 'x') + "🌏";
    // Keep enough input after each delimiter for a full vector scan.
    const auto input = "[\"" + text + "\",\"" + text + R"(\\end",")" + std::string(128, 'y') + "\"]";
    Dom dom;
    ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(dom, input)) << offset;
    EXPECT_EQ(dom[0].as<String>(), text);
    EXPECT_EQ(dom[1].as<String>(), text + "\\end");
  }
}

TEST(GenericDom, JsonStringEscapingAfterCopyAndMutation) {
  Dom dom;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(
      dom, R"({"short":"hello","long":"0123456789abcdefghi","escaped":"a\\b","x\"y":"\u007f"})"));
  Dom copy(dom.view());
  copy["short"] = "a\nb";
  copy["long"] = "quote\"";
  std::string out;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(copy, out));
  EXPECT_EQ(out, R"({"short":"a\nb","long":"quote\"","escaped":"a\\b","x\"y":"\u007f"})");
}

TEST(GenericDom, MutableDomReadModifyWriteAcrossFormats) {
  constexpr std::string_view input =
      R"({"flag":true,"count":10,"drop":"bye","nums":[1,2,3,4],"nested":{"a":"old","b":2}})";

  Elem<decode::dom | store::assign, encode::dom> elem;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(elem, input));
  Dom& dom = elem.value();

  // Overwrite existing values, insert new key, erase key.
  dom["flag"] = false;
  dom["count"] = 99;
  dom["added"] = "hello";
  EXPECT_TRUE(dom.erase("drop"));
  EXPECT_FALSE(dom.erase("drop"));
  EXPECT_FALSE(dom.contains("drop"));

  // Mutate nested object.
  dom["nested"]["a"] = "new";
  dom["nested"]["c"] = 3;

  // Mutate array: overwrite, erase middle, erase head, push_back.
  dom["nums"][1] = 20;
  EXPECT_TRUE(dom["nums"].erase(2));  // removes 3 -> [1, 20, 4]
  EXPECT_TRUE(dom["nums"].erase(0));  // removes 1 -> [20, 4]
  dom["nums"].push_back(50);          // -> [20, 4, 50]
  EXPECT_EQ(dom["nums"].size(), 3u);
  EXPECT_EQ(dom["nums"][0].as<Int64>(), 20);
  EXPECT_EQ(dom["nums"][1].as<Int64>(), 4);
  EXPECT_EQ(dom["nums"][2].as<Int64>(), 50);

  // Round-trip mutated DOM across all 7 formats.
  expect_cross_format_roundtrip<json::Writer<>, json::FastReader<>>(dom);
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(dom);
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(dom);
  expect_cross_format_roundtrip<bson::Writer<>, bson::Reader<>>(dom);
  expect_cross_format_roundtrip<flexbuffers::Writer<>, flexbuffers::Reader<>>(dom);
  expect_cross_format_roundtrip<toml::Writer<>, toml::Reader<>>(dom);
  expect_cross_format_roundtrip<yaml::Writer<>, yaml::Reader<>>(dom);

  // Clear container.
  dom["nums"].clear();
  EXPECT_EQ(dom["nums"].size(), 0u);
  dom["nums"].push_back(7);
  EXPECT_EQ(dom["nums"].size(), 1u);
  EXPECT_EQ(dom["nums"][0].as<Int64>(), 7);
}

TEST(GenericDom, MutableDomCloneSubtreeSelfAliasAndCompact) {
  constexpr std::string_view input =
      R"({"wrap":{"payload":{"id":7,"name":"alice","tags":["a","b"]}},"other":1})";

  Elem<decode::dom | store::assign, encode::dom> elem;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(elem, input));
  Dom& dom = elem.value();

  // Extract a specific key's object as an independent Dom.
  Dom sub = dom["wrap"]["payload"].clone();
  Dom sub2(std::as_const(dom)["wrap"]["payload"]);
  EXPECT_EQ(sub, sub2);
  ASSERT_TRUE(sub.is<Object>());
  EXPECT_EQ(sub["name"].as<String>(), "alice");

  // Mutating original does not affect cloned Dom, and vice versa.
  dom["wrap"]["payload"]["name"] = "changed";
  EXPECT_EQ(sub["name"].as<String>(), "alice");
  sub["tags"].push_back("c");
  EXPECT_EQ(dom["wrap"]["payload"]["tags"].size(), 2u);
  EXPECT_EQ(sub["tags"].size(), 3u);

  // Self-aliasing assignment: copy a subtree within the same Dom.
  ASSERT_TRUE(dom["copy"].try_set(dom["wrap"]["payload"].view()));
  EXPECT_EQ(dom["copy"]["id"].as<Int64>(), 7);
  EXPECT_EQ(dom["copy"]["name"].as<String>(), "changed");

  // Erase original and compact dead nodes/bytes.
  EXPECT_TRUE(dom.erase("wrap"));
  const Dom before_compact = dom;
  dom.compact();
  EXPECT_EQ(dom, before_compact);
  EXPECT_EQ(dom["copy"]["name"].as<String>(), "changed");
  EXPECT_EQ(dom["other"].as<Int64>(), 1);
}

TEST(GenericDom, AssigningAnAncestorReadsItBeforeCreatingTheDestination) {
  auto doc = Dom::object();
  doc["id"] = 7;
  doc["roles"].push_back("reader");
  const Dom snapshot = doc;
  ASSERT_TRUE(doc["history"]["prior"].try_set(doc.view()));
  EXPECT_EQ(doc.view()["history"]["prior"], snapshot.view());
  EXPECT_FALSE(doc.view()["history"]["prior"].contains("history"));
  doc["history"]["prior"]["roles"][0] = "editor";
  EXPECT_EQ(doc.view()["roles"][0], "reader");
  EXPECT_EQ(doc.view()["history"]["prior"]["roles"][0], "editor");

  // Replacing the root with a descendant must preserve its sibling links.
  ASSERT_TRUE(doc.root().try_set(doc["history"]["prior"]));
  doc.compact();
  EXPECT_EQ(doc.size(), 2u);
  EXPECT_EQ(doc.view()["id"], 7);
  EXPECT_EQ(doc.view()["roles"][0], "editor");
}

TEST(GenericDom, CopyWithinOneArenaReusesBytesButKeepsIndependentNodes) {
  auto doc = Dom::object();
  doc["left"]["text"] = std::string(2048, 'a');
  doc["left"]["nested"].push_back(42);
  doc["right"] = nullptr;
  doc["last"] = true;
  using Access = detail::DomInternalAccess;
  const auto initial_bytes = Access::arena(doc.view()).size();
  const auto initial_nodes = Access::nodes(doc.view()).size();
  ASSERT_TRUE(doc["right"].try_set(doc["left"]));
  EXPECT_EQ(Access::arena(doc.view()).size(), initial_bytes);
  EXPECT_EQ(Access::nodes(doc.view()).size(), initial_nodes + 5);
  doc["left"]["text"] = "changed";
  doc["right"]["nested"].push_back(43);
  doc.compact();
  EXPECT_EQ(doc.view()["left"]["text"], "changed");
  EXPECT_EQ(doc.view()["right"]["text"], std::string(2048, 'a'));
  EXPECT_EQ(doc.view()["left"]["nested"].size(), 1u);
  EXPECT_EQ(doc.view()["right"]["nested"][1], 43);
  EXPECT_EQ(doc.view()["last"], true);
}

TEST(GenericDom, CopyAndCompactDeepArraysUseNodeIndices) {
  constexpr std::size_t depth = 16384;
  Dom src = Dom::array();
  // DomRef assignment writes through, so rebind the handle via an optional.
  std::optional<DomRef> cursor{src.root()};
  for (std::size_t i = 0; i < depth; ++i) cursor.emplace(cursor->emplace_array());
  cursor->push_back(42);
  src.push_back("discard");
  ASSERT_TRUE(src.erase(1));
  auto copy = src.view().clone();
  src.reset();
  copy.compact();
  auto current = copy.view();
  for (std::size_t i = 0; i < depth; ++i) current = current[0];
  EXPECT_EQ(current[0], 42);
}

TEST(GenericDom, PendingPathsMayUseKeysAndValuesFromTheSameArena) {
  auto doc = Dom::object();
  doc["key"] = "prefix-role";
  const auto original = doc.view()["key"].as<String>();
  ASSERT_TRUE(original.has_value());
  const auto key = original->substr(7);
  const std::string path(4096, 'p');
  ASSERT_TRUE(doc[path].ensure_array(key));
  EXPECT_TRUE(doc.view()[path]["role"].is<Array>());

  const auto restored = doc.view()["key"].as<String>();
  ASSERT_TRUE(restored.has_value());
  const auto part = restored->substr(0, 6);
  const std::string other(8192, 'q');
  ASSERT_TRUE(doc[other]["label"].try_set(part));
  doc["key"] = "new";
  doc.compact();
  EXPECT_EQ(doc.view()[other]["label"], "prefix");
  EXPECT_TRUE(doc.view()[path]["role"].is<Array>());
}

TEST(GenericDom, CopyingBorrowedEscapesToAnotherNodeSurvivesCompaction) {
  std::string input = R"({"item":{"escaped":"a\nb\u0000c"},"copy":null})";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input.data(), input.size()));
  ASSERT_TRUE(doc["copy"].try_set(doc["item"]));
  const auto snapshot = doc.view()["copy"].clone();
  doc.compact();
  input.assign(input.size(), 'x');
  EXPECT_EQ(doc.view()["copy"], snapshot.view());
  EXPECT_EQ(doc.view()["item"]["escaped"], std::string_view("a\nb\0c", 5));
  doc["copy"]["escaped"] = "changed";
  EXPECT_EQ(doc.view()["item"]["escaped"], std::string_view("a\nb\0c", 5));
}

TEST(GenericDom, PendingArrayCapturesItsInputBeforeAddingParentKeys) {
  auto doc = Dom::object();
  doc["name"] = "Alice";
  const Dom original = doc;
  ASSERT_TRUE(doc["history"]["entries"].push_back(doc));
  EXPECT_EQ(doc.view()["history"]["entries"][0], original.view());

  const auto name = doc.view()["name"].as<String>();
  ASSERT_TRUE(name.has_value());
  const std::string path(4096, 'p');
  ASSERT_TRUE(doc[path]["names"].push_back(*name));
  EXPECT_EQ(doc.view()[path]["names"][0], "Alice");
  doc.compact();
  EXPECT_EQ(doc.view()["history"]["entries"][0], original.view());
  EXPECT_EQ(doc.view()[path]["names"][0], "Alice");
}

TEST(GenericDom, SavedPathsResolveExistingParentsBeforeCopying) {
  auto doc = Dom::object();
  auto stale = doc["a"]["b"];
  auto items = doc["group"]["items"];
  doc["a"] = false;
  doc["group"]["items"].push_back(1);
  using Access = detail::DomInternalAccess;
  const auto count = Access::nodes(doc.view()).size();
  EXPECT_FALSE(stale.try_set(doc));
  EXPECT_FALSE(stale.push_back(doc));
  EXPECT_EQ(Access::nodes(doc.view()).size(), count);
  ASSERT_TRUE(items.push_back(2));
  EXPECT_EQ(doc.view()["group"]["items"].size(), 2u);
  EXPECT_EQ(doc.view()["group"]["items"][1], 2);
}

TEST(GenericDom, EachReferenceToSharedBytesIsWrittenInFull) {
  auto doc = Dom::array();
  doc.push_back(std::string(4096, 'a'));
  const auto text = doc.view()[0];
  for (int i = 0; i < 8; ++i) doc.push_back(text);
  expect_cross_format_roundtrip<json::Writer<>, json::Reader<>>(doc);
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(doc);
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(doc);

  doc.push_back(BytesValue{.value = std::vector<std::byte>(4096, std::byte{0x5a})});
  const auto bytes = doc.view()[9];
  for (int i = 0; i < 8; ++i) doc.push_back(bytes);
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(doc);
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(doc);
}

TEST(GenericDom, FlexBuffersSharedStringsExpandInMessagePack) {
  // Two one-byte backwards offsets point to the same 64-byte string.
  const std::string text(64, 'x');
  const auto wire =
      std::string(1, '\x40') + text + std::string("\x00\x02\x42\x43\x14\x14\x04\x28\x01", 9);
  Document<> source;
  source.assign(wire);
  ASSERT_FALSE(parse<flexbuffers::Reader<>>(source));
  ASSERT_EQ(source->size(), 2u);
  std::string encoded;
  ASSERT_FALSE(dump<msgpack::Writer<>>(*source, encoded));
  Dom decoded;
  ASSERT_FALSE(detail::parse_value<msgpack::Reader<>>(decoded, encoded));
  EXPECT_EQ(decoded.view()[0], text);
  EXPECT_EQ(decoded.view()[1], text);
}

TEST(GenericDom, MutableDomUtf8ValidationAndInvalidOps) {
  Dom dom = Dom::object();
  dom["ok"] = "valid";

  // Invalid UTF-8 value must be rejected without corrupting existing value.
  const std::string bad_utf8("\xff\xfe", 2);
  EXPECT_FALSE(dom["ok"].try_set(std::string_view(bad_utf8)));
  EXPECT_EQ(dom["ok"].as<String>(), "valid");

  // Invalid UTF-8 key must be rejected without inserting an entry.
  EXPECT_FALSE(dom.set(std::string_view(bad_utf8), 123));
  EXPECT_EQ(dom.size(), 1u);
  DomRef bad_ref = dom[std::string_view(bad_utf8)];
  EXPECT_TRUE(bad_ref.empty());
  EXPECT_EQ(dom.size(), 1u);

  // Out-of-range array operations and non-container mutations fail safely.
  EXPECT_TRUE(dom[0].empty());
  EXPECT_TRUE(dom.push_back(1).empty());
  EXPECT_FALSE(dom.erase(0));
  EXPECT_FALSE(dom["ok"].erase("x"));
  dom["ok"].clear();
  EXPECT_EQ(dom["ok"].as<String>(), "valid");
  EXPECT_FALSE(dom["ok"].at("missing").has_value());
}

TEST(GenericDom, MutableDomReplayWithDomReader) {
  constexpr std::string_view input = R"({"id":1,"name":"old","tags":["a"]})";

  Elem<decode::dom | store::assign, encode::dom> elem;
  ASSERT_FALSE(hosq::detail::decode_into<json::FastReader<>>(elem, input));
  Dom& dom = elem.value();

  dom["id"] = 42;
  dom["name"] = "bob";
  dom["tags"].push_back("b");
  dom["extra"] = "temp";
  EXPECT_TRUE(dom.erase("extra"));

  TypedPayload typed;
  const auto err = hosq::detail::decode_into<DomReader>(typed, dom);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*typed.id, 42);
  EXPECT_EQ(*typed.name, "bob");
  EXPECT_EQ(*typed.tags, (std::vector<std::string>{"a", "b"}));
}

TEST(GenericDom, LazyMultiLevelDomRefAndNoReadSideEffects) {
  Dom doc = Dom::object();

  // Reading missing keys on a non-const Dom must NOT insert anything.
  EXPECT_FALSE(static_cast<bool>(doc["missing"]));
  EXPECT_FALSE(doc["missing"].exists());
  EXPECT_FALSE(doc["missing"]["deep"].exists());
  EXPECT_TRUE(doc["missing"].empty());
  EXPECT_FALSE(doc["missing"].is<String>());
  EXPECT_FALSE(doc["missing"]["deep"]["path"].is<Int64>());
  EXPECT_EQ(doc["missing"]["deep"].as<Int64>(), std::nullopt);
  EXPECT_EQ(doc.size(), 0u);

  // Explicit null value exists (unlike missing keys).
  doc["nil"] = nullptr;
  EXPECT_TRUE(doc["nil"].exists());
  EXPECT_TRUE(doc["nil"].is<Null>());
  EXPECT_TRUE(std::as_const(doc)["nil"].exists());
  EXPECT_FALSE(std::as_const(doc)["missing"].exists());
  EXPECT_TRUE(doc.exists());
  EXPECT_FALSE(Dom{}.exists());
  EXPECT_TRUE(doc.erase("nil"));

  // Multi-level lazy writes materialize intermediate objects only on write.
  doc["meta"]["role"] = "admin";
  doc["meta"]["nested"]["count"] = static_cast<std::uint64_t>(34);
  doc["tags"].push_back("dev");
  doc["tags"].push_back("cpp");

  EXPECT_EQ(doc.size(), 2u);
  EXPECT_EQ(doc["meta"]["role"].as<String>(), "admin");
  EXPECT_EQ(doc["meta"]["nested"]["count"].as<std::uint64_t>(), 34u);
  EXPECT_EQ(doc["tags"].size(), 2u);
  EXPECT_EQ(doc["tags"][0].as<String>(), "dev");
  EXPECT_EQ(doc["tags"][1].as<String>(), "cpp");

  // Failed write (invalid UTF-8) must NOT leave orphan intermediate objects.
  const std::string bad_utf8("\xff\xfe", 2);
  EXPECT_FALSE(doc["orphan"]["leaf"].try_set(std::string_view(bad_utf8)));
  EXPECT_FALSE(doc.contains("orphan"));

  // Direct DomRef-to-DomRef assignment copies the subtree (including aliasing).
  doc["copy"] = doc["meta"];
  EXPECT_EQ(doc["copy"], doc["meta"]);
  doc["meta"]["role"] = "user";
  EXPECT_EQ(doc["copy"]["role"].as<String>(), "admin");

  // ensure_object / ensure_array create if missing, reuse if matching, reject
  // if existing key holds a different kind.
  EXPECT_EQ(doc.ensure_object("meta")["role"].as<String>(), "user");
  EXPECT_TRUE(doc.ensure_array("meta").empty());
  doc.ensure_array("nums").push_back(7);
  EXPECT_EQ(doc["nums"][0].as<Int64>(), 7);
}

TEST(GenericDom, MutableDomExtendedTypesAndMutableIteration) {
  static_assert(std::forward_iterator<DomArrayRef::Iterator>);
  static_assert(std::forward_iterator<DomObjectRef::Iterator>);

  Dom doc = Dom::object();
  const BytesValue bin{.value = {std::byte{0xde}, std::byte{0xad}}, .subtype = 0};
  const InstantValue ts{.seconds = 1700000000, .nanoseconds = 42};
  const LocalDateValue ld{.year = 2026, .month = 12, .day = 8};
  const ExtensionValue ext{.type = 5, .payload = {std::byte{0x7f}}};

  doc["bin"] = bin;
  doc["ts"] = ts;
  doc["date"] = ld;
  doc["ext"] = ext;

  EXPECT_EQ(doc["bin"].as<Binary>(), bin);
  EXPECT_EQ(doc["ts"].as<Instant>(), ts);
  EXPECT_EQ(doc["date"].as<LocalDate>(), ld);
  EXPECT_EQ(doc["ext"].as<Extension>(), ext);

  // Mutable array & object iteration directly via as<Array>() / as<Object>().
  Dom list = Dom::object();
  list["users"].emplace_object()["name"] = "alice";
  list["users"].emplace_object()["name"] = "bob";

  const auto users = list["users"].as<Array>();
  ASSERT_TRUE(users.has_value());
  for (DomRef u : *users) {
    u["active"] = true;
  }
  EXPECT_EQ(list["users"][0]["active"].as<Bool>(), true);
  EXPECT_EQ(list["users"][1]["active"].as<Bool>(), true);

  Dom flags = Dom::object();
  flags["a"] = nullptr;
  flags["b"] = 1;
  flags["c"] = nullptr;
  const auto obj = flags.as<Object>();
  ASSERT_TRUE(obj.has_value());
  for (auto [k, v] : *obj) {
    if (v.is<Null>()) v = 0;
  }
  EXPECT_EQ(flags["a"].as<Int64>(), 0);
  EXPECT_EQ(flags["b"].as<Int64>(), 1);
  EXPECT_EQ(flags["c"].as<Int64>(), 0);
}

template <class R>
void expect_duplicate(std::string_view input) {
  Elem<decode::dom | store::assign, encode::dom> elem;
  const auto error = hosq::detail::decode_into<R>(elem, input);
  EXPECT_EQ(error.code, ErrorCode::duplicate_member) << error.detail;
}

TEST(GenericDom, JsonDuplicateIndexAcrossSiblingAndNestedObjects) {
  std::string members;
  for (int i = 0; i < 140; ++i) {
    if (i) members += ',';
    members += "\"" + std::to_string(i) + "\":0";
  }
  const auto child = "{" + members + "}";
  const auto prefix = "{" + members + ",\"children\":[" + child + "," + child;
  Dom result;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(result, prefix + "],\"tail\":1}"));
  EXPECT_EQ(result["children"][1]["139"].as<Int64>(), 0);
  EXPECT_EQ(result["tail"].as<Int64>(), 1);
  expect_duplicate<json::Reader<json::ParseOption().check_duplication(true)>>(prefix +
                                                                              R"(],"\u0031":2})");
  expect_duplicate<json::Reader<json::ParseOption().check_duplication(true)>>(
      prefix + ",{" + members + R"(,"139":1}]})");
  expect_duplicate<json::Reader<json::ParseOption().check_duplication(true)>>(
      R"({"a":1,"\u0061":2})");
  expect_duplicate<json::Reader<json::ParseOption().check_duplication(true)>>(R"({"":1,"":2})");
}

TEST(GenericDom, RejectsDuplicateMapKeysAcrossFormats) {
  using namespace std::string_view_literals;
  constexpr auto escaped = R"({"child":{"a":1,"\u0061":2}})"sv;
  expect_duplicate<json::Reader<json::ParseOption().check_duplication(true)>>(escaped);

  expect_duplicate<json::Reader<json::ParseOption().check_duplication(true)>>(
      R"({"0":0,"1":0,"2":0,"3":0,"4":0,"5":0,"6":0,"7":0,"8":0,"0":1})");
  expect_duplicate<toml::Reader<>>("a=1\na=2\n");
  expect_duplicate<yaml::Reader<yaml::ParseOption().check_duplication(true)>>("a: 1\na: 2\n");
  // Two BSON int32 elements with the same name.
  expect_duplicate<bson::Reader<bson::ParseOption().check_duplication(true)>>(
      "\x13\0\0\0\x10"
      "a\0\1\0\0\0\x10"
      "a\0\2\0\0\0\0"sv);
  // A FlexBuffers map with keys ["a", "a"] and values [1, 2].
  expect_duplicate<flexbuffers::Reader<flexbuffers::ParseOption().check_duplication(true)>>(
      "\x61\x00\x02\x03\x04\x02\x01\x02\x01\x02\x04\x04\x04\x24\x01"sv);
  // Both encodings of integer 1 name the same key.
  expect_duplicate<cbor::Reader<cbor::ParseOption().check_duplication(true)>>(
      "\xa2\x01\x00\x18\x01\x01"sv);
  expect_duplicate<msgpack::Reader<msgpack::ParseOption().check_duplication(true)>>(
      "\x82\x01\x00\xcc\x01\x01"sv);
}

TEST(GenericDom, DistinguishesIntegerAndStringKeysWithinEachMap) {
  using namespace std::string_view_literals;
  // [{1: 0, "1": 1}, {1: 2}]
  Elem<decode::dom | store::assign, encode::dom> elem;
  const auto err =
      hosq::detail::decode_into<cbor::Reader<>>(elem, "\x82\xa2\x01\x00\x61\x31\x01\xa1\x01\x02"sv);
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(elem.value()[0].size(), 2U);
  EXPECT_EQ(elem.value()[0]["1"].as<Int64>(), 1);
  EXPECT_EQ(elem.value()[1].size(), 1U);
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(elem.value());
}

TEST(GenericDom, NonStringMapKeysInCborAndMsgPack) {
  // Raw CBOR map of 5 pairs:
  //   1: "ES256"
  //   -1: 42
  //   "alg": true
  //   [1, 2]: "arr_key"
  //   {"k": 9}: "obj_key"
  const std::string cbor_wire = {
      '\xa5',                                              // map(5)
      '\x01',                                              // key: 1
      '\x65', 'E',    'S',    '2',    '5', '6',            // val: "ES256"
      '\x20',                                              // key: -1
      '\x18', '\x2a',                                      // val: 42
      '\x63', 'a',    'l',    'g',                         // key: "alg"
      '\xf5',                                              // val: true
      '\x82', '\x01', '\x02',                              // key: [1, 2]
      '\x67', 'a',    'r',    'r',    '_', 'k', 'e', 'y',  // val: "arr_key"
      '\xa1', '\x61', 'k',    '\x09',                      // key: {"k": 9}
      '\x67', 'o',    'b',    'j',    '_', 'k', 'e', 'y',  // val: "obj_key"
  };

  Elem<decode::dom | store::assign, encode::dom> elem;
  const auto err = hosq::detail::decode_into<cbor::Reader<>>(elem, std::string_view(cbor_wire));
  ASSERT_FALSE(err) << err.detail;
  const Dom& dom = elem.value();
  ASSERT_TRUE(dom.is<Object>());
  ASSERT_EQ(dom.size(), 5u);

  // String-key lookup still works seamlessly alongside non-string keys.
  EXPECT_EQ(dom["alg"], true);
  EXPECT_FALSE(dom["missing"].exists());

  const auto obj = dom.as<Object>();
  ASSERT_TRUE(obj.has_value());
  EXPECT_EQ((*obj)[0].key, 1);
  EXPECT_EQ((*obj)[0].value, "ES256");
  EXPECT_EQ((*obj)[1].key, -1);
  EXPECT_EQ((*obj)[1].value, 42);
  EXPECT_EQ((*obj)[2].key, "alg");
  EXPECT_EQ((*obj)[2].value, true);
  ASSERT_TRUE((*obj)[3].key.is<Array>());
  EXPECT_EQ((*obj)[3].key[0], 1);
  EXPECT_EQ((*obj)[3].key[1], 2);
  EXPECT_EQ((*obj)[3].value, "arr_key");
  ASSERT_TRUE((*obj)[4].key.is<Object>());
  EXPECT_EQ((*obj)[4].key["k"], 9);
  EXPECT_EQ((*obj)[4].value, "obj_key");

  // Round-trip through CBOR and MessagePack.
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(dom);
  expect_cross_format_roundtrip<msgpack::Writer<>, msgpack::Reader<>>(dom);

  // JSON rejects non-string object keys cleanly.
  std::string json_out;
  json::Writer<> json_writer(json_out);
  EXPECT_FALSE(hosq_encode_custom_value(dom, json_writer));
  EXPECT_TRUE(json_writer.error().has_error());
}

TEST(GenericDom, EscapedValuesSurviveCopyAndCompaction) {
  for (const auto key : {"name", R"(na\u006de)"}) {
    const auto input = std::string("{\"") + key + R"(": "a\u0000b\n", "other":"\u6771"})";
    Dom doc;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, std::string_view(input)));
    Dom copy = doc;
    EXPECT_EQ(doc.view()["name"], std::string_view("a\0b\n", 4));
    copy["extra"] = std::string(256, 'x');
    copy.compact();
    EXPECT_EQ(copy.view()["other"], "東");
    EXPECT_EQ(copy.view()["name"], std::string_view("a\0b\n", 4));
  }
  Dom scalar;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(scalar, std::string_view(R"("a\tb")")));
  EXPECT_EQ(scalar.view(), "a\tb");
}

TEST(GenericDom, BorrowedJsonRestoresExactLengthRecordTails) {
  using R = json::Reader<>;
  std::string rows = "[";
  for (int i = 0; i < 96; ++i) rows += R"({"id":12,"name":"abcd","flag":true},)";
  for (const auto* last :
       {R"({"id":456,"name":"日\n本","flag":false}])", R"({"id":456,"name":"abcd","flag":false}])",
        R"({"id":456,"name":"abcd","flag":true,}])", R"({"id":456,"name":"\uDC00","flag":true}])",
        R"({"id":456,"name":"abcd","id":1}])", R"({"id":456,"name":"abcd","flag":tru])"}) {
    for (std::size_t pad = 0; pad <= 48; ++pad) {
      const auto input = rows + last + std::string(pad, ' ');
      // Allocate exactly the wire length, with no terminator or padding.
      // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
      auto bytes = std::make_unique<char[]>(input.size());
      std::ranges::copy(input, bytes.get());
      Dom doc, expected;
      const auto reference = hosq::detail::parse_value<R>(expected, std::string_view(input));
      const auto result = hosq::detail::parse_value<R>(doc, bytes.get(), input.size());
      ASSERT_EQ(std::string_view(bytes.get(), input.size()), input);
      ASSERT_EQ(result.code, reference.code);
      ASSERT_EQ(result.offset, reference.offset);
      ASSERT_EQ(result.path, reference.path);
      if (result) {
        EXPECT_TRUE(doc.empty());
      } else {
        EXPECT_EQ(doc, expected);
        const auto name = doc[96]["name"].as<String>();
        ASSERT_TRUE(name.has_value());
        EXPECT_EQ(name->data(), bytes.get() + input.rfind(R"("name":")") + 8);
      }
    }
  }
}

TEST(GenericDom, BorrowedJsonShortCodesResumeAtMixedOrInvalidTail) {
  std::string prefix = "[";
  for (int i = 0; i < 128; ++i) prefix += "\n  \"ABCD\",";
  for (auto last : {"\n  \"EFGH\"]", "\n  \"ab\\nX\"]", "\t\"xy\"]", "\n  \"abc", "\n  \"abcd\"x]",
                    "\n  \"a\001bc\"]"}) {
    auto wire = prefix + last;
    Dom doc;
    auto result = hosq::detail::parse_value<json::Reader<>>(doc, wire.data(), wire.size());
    const std::string_view tail(last);
    EXPECT_EQ(result.is_ok(),
              tail == "\n  \"EFGH\"]" || tail == "\n  \"ab\\nX\"]" || tail == "\t\"xy\"]");
  }
}

TEST(GenericDom, BorrowedJsonMovesAndCopiesKeepIndependentDecodeState) {
  using R = json::Reader<>;
  std::string input =
      " \n"
      R"({"note":"a\nb","other":"\u65e5"})";
  const auto original = input;
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<R>(doc, input.data(), input.size()));
  Dom copy = doc;
  Dom moved;
  moved = std::move(doc);
  ASSERT_FALSE(hosq::detail::parse_value<R>(doc, R"({"note":"new"})"));
  EXPECT_EQ(copy.view()["note"], "a\nb");
  EXPECT_EQ(input, original);
  const auto offset = input.find("a\\nb");
  EXPECT_EQ(moved.view()["note"], "a\nb");
  EXPECT_EQ(input[offset - 1], '\0');
  EXPECT_EQ(input.substr(offset, 3), "a\nb");
  moved.compact();
  input.assign(input.size(), 'x');
  EXPECT_EQ(moved.view()["other"], "日");
  EXPECT_EQ(copy.view()["other"], "日");
  EXPECT_EQ(doc.view()["note"], "new");
}

TEST(GenericDom, CompactObjectStringIndexHandlesBlockAndInputBoundaries) {
  for (std::size_t n : {63, 64, 65, 127, 128, 129, 511, 512, 513}) {
    for (auto [tail, invalid] :
         {std::pair{R"(","z":"hi"})", false}, std::pair{R"(","z":"\u0061"})", false},
          std::pair{R"(","z":"日"})", false}, std::pair{R"(","z":"\q"})", true},
          std::pair{R"(","a":0})", false}, std::pair{R"(","z":")", true}}) {
      const std::string prefix = R"({"a":")";
      auto input =
          prefix + std::string(n + 1 - prefix.size() - std::string_view(tail).size(), 'x') + tail;
      Dom owned, borrowed;

      const auto a = hosq::detail::parse_value<json::Reader<>>(owned, input);
      const auto b = hosq::detail::parse_value<json::Reader<>>(borrowed, input.data(), input.size());
      ASSERT_EQ(a.has_error(), invalid) << tail;
      ASSERT_EQ(b.has_error(), invalid) << tail;
      if (!invalid) {
        EXPECT_EQ(owned, borrowed);
      }
    }
  }
}

TEST(GenericDom, BorrowedJsonDecodesOnlyAccessedStringsInPlace) {
  std::string input = R"({"plain":"text","note":"a\u0000b\n","other":"\ud83d\ude03"})";
  const std::string wire = input;
  const auto note_offset = input.find("a\\u");
  const auto other_offset = input.find("\\ud83d");
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input.data(), input.size()));
  EXPECT_EQ(input, wire);
  const auto plain = doc["plain"].as<String>();
  ASSERT_TRUE(plain);
  EXPECT_EQ(plain->data(), input.data() + input.find("text"));
  const auto note = doc["note"].as<String>();
  ASSERT_TRUE(note);
  EXPECT_EQ(note->data(), input.data() + note_offset);
  EXPECT_EQ(*note, std::string_view("a\0b\n", 4));
  EXPECT_EQ(input.substr(other_offset), wire.substr(other_offset));
  EXPECT_EQ(doc.view()["note"], *note);
  doc.compact();
  input.assign(input.size(), 'x');
  EXPECT_EQ(doc.view()["other"], "😃");
  EXPECT_EQ(doc.view()["note"], std::string_view("a\0b\n", 4));
}

template <bool Borrowed>
static auto direct_json_accepts(std::string wire) -> bool {
  const auto size = wire.size();
  if constexpr (!Borrowed) wire.append(16, '\0');
  detail::DomData data;
  data.nodes.reserve(16);
  ext::json_dom_detail::DirectJsonDomParser<json::Reader<>, Borrowed, true> parser{
      .data = &data, .base = wire.data(), .end = wire.data() + size, .max_depth = 128};
  char* cursor = wire.data() + 1;
  return parser.run(cursor, wire.front() == '{') && cursor == parser.end;
}

TEST(GenericDom, DirectJsonWhitespaceHintAllowsMixedLayouts) {
  for (const auto prefix : {"", " ", "\n  ", "\r\n", "\t\t"}) {
    for (const auto body : {R"({"a":1, "b" :  [2,3], "c":true})", "[1,\n  2,\t3, {\"k\": \r\n 4},5]",
                            "[\n    ]", "{\t}"}) {
      std::string wire(body);
      wire.insert(1, prefix);
      EXPECT_TRUE(direct_json_accepts<true>(wire)) << wire;
      EXPECT_TRUE(direct_json_accepts<false>(wire)) << wire;
    }
    for (const auto body : {"[1,\n ]", "[1,\v2]", "{\"x\":  ", "[", "{"}) {
      std::string wire(body);
      wire.insert(1, prefix);
      EXPECT_FALSE(direct_json_accepts<true>(wire)) << wire;
      EXPECT_FALSE(direct_json_accepts<false>(wire)) << wire;
    }
  }
}

TEST(GenericDom, DirectJsonParserHandlesEscapedKeysWithoutReplay) {
  for (const auto width : {0, 8, 16, 140}) {
    std::string prefix = "{";
    for (int i = 0; i < width; ++i) prefix += R"("field)" + std::to_string(i) + R"(":[1,{"x":2}],)";
    prefix += R"("a\u0000b":{"\u0061":1},"\uD83D\uDE03":2,)";
    for (auto [tail, invalid] :
         {std::pair{R"("plain":3})", false}, std::pair{R"("a\u0000\u0062":3})", true},
          std::pair{R"("😃":3})", true}}) {
      const auto wire = prefix + tail;
      EXPECT_EQ(direct_json_accepts<false>(wire), !invalid);
      EXPECT_EQ(direct_json_accepts<true>(wire), !invalid);
    }
  }
}

TEST(GenericDom, BorrowedJsonKeyEqualityCopyEditAndDump) {
  std::string input = R"({"\u006b":"one\ttwo","other":"\u0061"})";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input.data(), input.size()));
  const auto original = input;
  Dom copy = doc;
  EXPECT_EQ(input, original);
  std::string encoded;
  ASSERT_FALSE(dump<msgpack::Writer<>>(doc, encoded));
  Dom decoded;
  ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(decoded, encoded));
  EXPECT_EQ(decoded.view()["k"], "one\ttwo");
  doc["extra"] = "new";
  input.clear();
  EXPECT_EQ(copy.view()["other"], "a");
  EXPECT_EQ(doc.view()["k"], "one\ttwo");
  EXPECT_EQ(copy, decoded);
}

TEST(GenericDom, BorrowedJsonReplaysDecodedTokenBytes) {
  std::string wire = R"({"na\u006de":"a\nb"})";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, wire.data(), wire.size()));
  DomReader reader;
  DomReader::state_type state;
  reader.reset(state, doc.view());
  ASSERT_TRUE(reader.next_token(state));
  for (auto text : {std::string_view("name"), std::string_view("a\nb")}) {
    ASSERT_TRUE(reader.next_token(state));
    const auto token = reader.current_token(state);
    EXPECT_EQ(reader.input(state).as_string_view().substr(token.offset, token.length), text);
  }
}

TEST(GenericDom, BorrowedJsonRejectsMalformedOrDuplicateInputBeforeAccess) {
  for (std::string wire : {R"({"a":0,"\u0061":2})", R"({"x":"\uD800"})", R"(["\q"])",
                           "[\"\xc0\xaf\"]", "[1,]", "[1", "[false", "{\"x\": 1.2", "[]x", "{"}) {
    Dom doc = Dom::null();
    Dom expected;
    const auto diagnostic =
        hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
            expected, std::string_view(wire));
    const auto error =
        hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
            doc, wire.data(), wire.size());
    ASSERT_TRUE(diagnostic) << wire;
    EXPECT_EQ(error.code, diagnostic.code) << wire;
    EXPECT_EQ(error.offset, diagnostic.offset) << wire;
    EXPECT_EQ(error.path, diagnostic.path);
    EXPECT_TRUE(doc.is<Null>());
  }
}

TEST(GenericDom, ShortStringRunsResumeAtWhitespaceAndInvalidBytes) {
  using R = json::Reader<>;
  for (const bool borrow : {false, true}) {
    auto read = [&](Dom& doc, std::string& input) -> Error {
      return borrow ? hosq::detail::parse_value<R>(doc, input.data(), input.size())
                    : hosq::detail::parse_value<R>(doc, input);
    };
    std::string input = R"(["a", "ABCD","1234",
    "WXYZ","a\nb","日本",null,{"ok":true}])";
    Dom doc;
    ASSERT_FALSE(read(doc, input));
    EXPECT_EQ(doc.size(), 8u);
    EXPECT_EQ(doc.view()[3], "WXYZ");
    EXPECT_EQ(doc.view()[4], "a\nb");
    EXPECT_EQ(doc.view()[5], "日本");
    EXPECT_EQ(doc.view()[7]["ok"], true);
    for (int pos = 0; pos < 4; ++pos) {
      for (int b = 0; b <= 255; ++b) {
        std::string wire = R"(["ABCD","abcd"])";
        wire[9 + pos] = static_cast<char>(b);
        const bool valid = b >= 32 && b < 128 && b != '"' && (b != '\\' || pos == 0);
        Dom result;
        EXPECT_EQ(!read(result, wire), valid) << pos << " " << b;
      }
    }
    for (std::string bad : {R"(["ABCD",)", R"(["ABCD","abcd")", R"(["ABCD","abcd" 2])"}) {
      Dom result;
      EXPECT_TRUE(read(result, bad));
    }
  }
}

TEST(GenericDom, FactoriesAndSubtreesUseTheSameDomType) {
  using Document = hosq::Dom;
  static_assert(std::same_as<decltype(Document::null()), Document>);
  static_assert(std::same_as<decltype(Document::array()), Document>);
  static_assert(std::same_as<decltype(Document::object()), Document>);
  auto doc = Document::object();
  auto items = Document::array();
  items.push_back(42);
  doc["items"] = items;
  EXPECT_EQ(doc.view()["items"][0], 42);
  std::string output;
  ASSERT_FALSE(dump<json::Writer<>>(doc, output));
  EXPECT_EQ(output, R"({"items":[42]})");
  Document restored(doc.view());
  EXPECT_EQ(restored, doc);
}

TEST(GenericDom, ReservedNodesGrowAcrossReaderPolicies) {
  using R = json::Reader<json::ParseOption().jit(false)>;
  hosq::Dom doc{128};
  ASSERT_TRUE(doc.empty());
  ASSERT_EQ(doc.node_capacity(), 128u);
  EXPECT_TRUE((hosq::detail::parse_value<
               json::Reader<json::ParseOption().jit(false).check_duplication(true)>>(
      doc, R"({"x":1,"x":2})")));
  EXPECT_TRUE(doc.empty());
  EXPECT_EQ(doc.node_capacity(), 128u);
  ASSERT_FALSE(hosq::detail::parse_value<R>(doc, R"({"x":1})"));
  if constexpr (detail::use_fast_paths) EXPECT_EQ(doc.node_capacity(), 128u);
  for (int i = 0; i < 100; ++i) ASSERT_TRUE(doc.set(std::to_string(i), i));
  EXPECT_GT(doc.node_capacity(), 128u);
  EXPECT_EQ(doc.view()["99"], 99);
  doc.compact();
  auto copy = doc;
  EXPECT_EQ(copy, doc);
  doc = Dom::array();
  ASSERT_FALSE(hosq::detail::parse_value<R>(doc, "[true]"));
  EXPECT_TRUE(hosq::detail::parse_value<R>(doc, "[false]x"));
  EXPECT_EQ(doc.view()[0], true);
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, "[]"));
  EXPECT_EQ(doc.size(), 0u);
}

TEST(GenericDom, InitialNodeCapacityAppliesToBorrowedAndOwnedJson) {
  for (const bool borrow : {false, true}) {
    std::string short_input = R"({"key":"value"})";
    hosq::Dom doc{128};
    if (borrow) {
      ASSERT_FALSE(
          hosq::detail::parse_value<json::Reader<>>(doc, short_input.data(), short_input.size()));
    } else {
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, short_input));
    }
    if (borrow || detail::use_fast_paths) EXPECT_EQ(doc.node_capacity(), 128u);
    EXPECT_EQ(doc.view()["key"], "value");

    std::string dense = "[0";
    for (int i = 1; i < 160; ++i) dense += ",1";
    dense += "]";
    Dom small{32};
    if (borrow) {
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(small, dense.data(), dense.size()));
    } else {
      ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(small, dense));
    }
    EXPECT_EQ(small.size(), 160u);
    EXPECT_GE(small.node_capacity(), 161u);
    EXPECT_EQ(small.view()[159], 1);
  }
}

TEST(GenericDom, ReservedInputPrefixBoundariesAndAliasedKeys) {
  for (const auto length : {488, 489, 490, 4096}) {
    const std::string text(length, 'x');
    const std::string input = R"({"k":")" + text + R"("})";
    hosq::Dom doc{128};
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
    EXPECT_EQ(doc.view()["k"], text);
    if constexpr (detail::use_fast_paths) EXPECT_EQ(doc.node_capacity(), 128u);
    const auto alias = doc["k"].as<String>();
    ASSERT_TRUE(alias.has_value());
    EXPECT_FALSE(doc.ensure_array(*alias).empty());
    EXPECT_TRUE(doc.contains(text));
  }

  std::string input = R"({"name":"alias","items":[0)";
  for (int i = 0; i < 90; ++i) input += ",1";
  input += "]}";
  Dom doc{32};
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
  ASSERT_GT(doc.node_capacity(), 32u);
  const auto alias = doc["name"].as<String>();
  ASSERT_TRUE(alias.has_value());
  EXPECT_FALSE(doc.ensure_object(*alias).empty());
  EXPECT_TRUE(doc.contains("alias"));
}

TEST(GenericDom, OwnedJsonGrowthCopyMoveAndByteAppend) {
  for (const int count : {2, 150, 2100}) {
    std::string input = R"(["first","a\u0020b")";
    for (int i = 0; i < count; ++i) input += ",0";
    input += "]";
    Dom doc;
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, input));
    input.assign(input.size(), 'x');
    Dom copy = doc;
    Dom moved = std::move(doc);
    ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, R"({"new":true})"));
    EXPECT_EQ(copy.view()[1], "a b");
    EXPECT_EQ(moved.view()[0], "first");
    for (int i = 0; i < 96; ++i) moved.push_back(i);
    moved[0] = "edited";
    EXPECT_EQ(moved.view()[1], "a b");
    EXPECT_EQ(copy.view()[0], "first");
    const auto first = copy[0].as<String>();
    ASSERT_TRUE(first.has_value());
    copy[1] = *first;
    EXPECT_EQ(copy.view()[1], "first");
    moved.compact();
    EXPECT_EQ(moved.view()[0], "edited");
    EXPECT_EQ(moved.view()[1], "a b");
    EXPECT_TRUE(
        (hosq::detail::parse_value<json::Reader<json::ParseOption().check_duplication(true)>>(
            moved, R"({"x":1,"x":2})")));
    EXPECT_EQ(moved.view()[0], "edited");
  }
}

TEST(GenericDom, CompactPacksOnlyLiveBytesAndReleasesBorrowedInput) {
  std::string wire =
      R"({"gone":{"payload":"never\u0020used"},"keep":["a\u0000b","read\nfirst","",42]})";
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<json::Reader<>>(doc, wire.data(), wire.size()));
  ASSERT_TRUE(doc.erase("gone"));
  EXPECT_EQ(doc.view()["keep"][1], "read\nfirst");
  const auto before = wire;
  doc.compact();
  EXPECT_EQ(wire, before);
  EXPECT_EQ(detail::DomInternalAccess::arena(doc.view()).size(),
            std::string_view("keep").size() + 3 + std::string_view("read\nfirst").size());
  EXPECT_EQ(detail::DomInternalAccess::nodes(doc.view()).size(), 7u);
  wire.assign(wire.size(), 'x');
  EXPECT_EQ(doc.view()["keep"][0], std::string_view("a\0b", 3));
  EXPECT_EQ(doc.view()["keep"][1], "read\nfirst");
  EXPECT_EQ(doc.view()["keep"][2], "");
  EXPECT_EQ(doc.view()["keep"][3], 42);
  EXPECT_FALSE(doc.contains("gone"));
  doc["keep"].push_back("later");
  doc.compact();
  EXPECT_EQ(doc.view()["keep"][4], "later");
}

TEST(GenericDom, CompactPreservesContainerKeysAndBinaryPayloadsAfterErase) {
  // A CBOR map with an array key and a byte string containing an embedded NUL.
  constexpr std::string_view input{"\xa2\x81\x01\x43x\0y\x61z\x01", 10};
  Dom doc;
  ASSERT_FALSE(hosq::detail::parse_value<cbor::Reader<>>(doc, input));
  ASSERT_TRUE(doc.erase("z"));
  const auto previous = doc;
  doc.compact();
  EXPECT_EQ(doc, previous);
  expect_cross_format_roundtrip<cbor::Writer<>, cbor::Reader<>>(doc);
}

}  // namespace
