#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <utility>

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
#include "hosq/format/yaml/reader.hh"
#include "hosq/hosq.hh"

namespace {

struct AllocationCounter {
  bool counting = false;
  std::size_t allocations = 0;
};

auto counter() noexcept -> AllocationCounter& {
  static AllocationCounter state;
  return state;
}

auto allocate(std::size_t size) -> void* {
  if (counter().counting) ++counter().allocations;
  // The replacement operator new must allocate without calling itself.
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
  if (auto* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc{};
}

}  // namespace

// Only this standalone executable overrides allocation. Inputs and outputs
// are set up before counting. Only reuse tests prime their buffers.
auto operator new(std::size_t size) -> void* { return allocate(size); }

auto operator new[](std::size_t size) -> void* { return allocate(size); }

void operator delete(void* p) noexcept {
  // Match allocate() in the replacement global new.
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
  std::free(p);
}

void operator delete[](void* p) noexcept { ::operator delete(p); }

void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {

using namespace hosq;

void check(bool good, const char* label) {
  if (!good) {
    std::cerr << label << " (allocations: " << counter().allocations << ")\n";
    std::abort();
  }
}

template <class Run>
auto count_allocations(Run run) -> std::size_t {
  auto& state = counter();
  state.allocations = 0;
  state.counting = true;
  run();
  state.counting = false;
  return state.allocations;
}

void test_small_projection() {
  struct Projection {
    Field<"id", types::Int64> id;
    Optional<"payload", types::String> payload;
  };

  const auto input = R"({"id":1,"payload":")" + std::string(131072, 'x') + R"("})";
  Document<Projection> doc;
  doc.assign(std::string_view(input));
  check(!parse<json::Reader<>>(doc), "projection parse failed");
  (*doc->payload).reset();
  std::string output;
  output.reserve(1024);
  check(count_allocations([&]() -> void {
          check(!dump<json::Writer<>>(doc, output), "projection write failed");
        }) == 0,
        "projection reserved the entire source");
  check(output == R"({"id":1})", "projection contents changed");
}

struct SampleSeries {
  Field<"samples", types::Array<types::Int64>> samples;
};

template <class Reader>
void check_series_reuse(std::string_view input) {
  hosq::Document<SampleSeries> doc;
  auto read = [&]() -> void {
    doc.assign(input);
    check(!parse<Reader>(doc), "typed series parse failed");
    const auto samples = *doc->samples;
    check(samples.size() == 2048 && samples[32] == 32 && samples.back() == 2047,
          "typed series contents changed");
  };
  read();
  check(count_allocations([&]() -> void {
          for (int i = 0; i < 3; ++i) {
            doc.reset();
            read();
          }
        }) == 0,
        "typed series reallocated its backing storage");
}

void test_series_reuse() {
  std::array<std::int64_t, 2048> numbers{};
  std::string list;
  for (std::size_t i = 0; i < numbers.size(); ++i) {
    numbers[i] = static_cast<std::int64_t>(i);
    if (i != 0) list += ", ";
    list += std::to_string(i);
  }
  check_series_reuse<json::Reader<>>("{\"samples\":[" + list + "]}");
  check_series_reuse<toml::Reader<>>("samples = [" + list + "]\n");
  check_series_reuse<yaml::Reader<>>("samples: [" + list + "]\n");
  SampleSeries series;
  *series.samples = numbers;
  auto binary = [&]<class Reader, class Writer>() -> void {
    std::string input;
    check(!dump<Writer>(series, input), "series fixture construction failed");
    check_series_reuse<Reader>(input);
  };
  binary.template operator()<msgpack::Reader<>, msgpack::Writer<>>();
  binary.template operator()<cbor::Reader<>, cbor::Writer<>>();
  binary.template operator()<bson::Reader<>, bson::Writer<>>();
  binary.template operator()<flexbuffers::Reader<>, flexbuffers::Writer<>>();
}

struct MessageTable {
  Field<"messages", types::Mapping<types::String, types::String>> messages;
};

template <class T>
void check_flexbuffers_writes(std::string_view wire) {
  using Writer = flexbuffers::Writer<>;
  hosq::Document<T> doc;
  doc.assign(wire);
  check(!parse<json::Reader<>>(doc), "FlexBuffers source parse failed");
  std::string expected;
  check(!dump<Writer>(*doc, expected), "standalone FlexBuffers write failed");
  std::string output;
  check(!dump<Writer>(doc, output), "initial FlexBuffers write failed");
  check(output == expected, "initial FlexBuffers bytes changed");

  auto moved = std::move(doc);
  auto repeat = [&]() -> void {
    output.clear();
    check(!dump<Writer>(moved, output), "repeated FlexBuffers write failed");
    check(output == expected, "reused workspace changed FlexBuffers bytes");
  };
  check(count_allocations(repeat) == 0, "moved document lost its writer storage");
  moved.reset();
  moved.assign(wire);
  check(!parse<json::Reader<>>(moved), "repeated source parse failed");
  check(count_allocations(repeat) == 0, "document reset lost its writer storage");
}

void test_flexbuffers_writes() {
  // Exceed both inline capacities and force a key sort.
  std::string wire = R"({"messages":{)";
  for (int i = 95; i >= 0; --i) {
    if (i != 95) wire += ',';
    wire += R"("label-)" + std::to_string(i) + R"(":"text")";
  }
  wire += "}}";
  check_flexbuffers_writes<MessageTable>(wire);
  check_flexbuffers_writes<Dom>(wire);
}

template <class Reader>
void check_mapping_reuse(std::string_view wire) {
  hosq::Document<MessageTable> doc;
  auto read = [&]() -> void {
    doc.reset();
    doc.assign(wire);
    check(!parse<Reader>(doc), "text mapping parse failed");
    const auto& entries = doc->messages.entries();
    check(entries.size() == 2 && entries.front().first == "a" && entries.back().second == "two",
          "reused mapping lost entries");
  };
  read();
  check(count_allocations(read) == 0, "reused text mapping allocated");
}

void test_mapping_reuse() {
  check_mapping_reuse<json::Reader<>>(R"({"messages":{"a":"one","b":"two"}})");
  check_mapping_reuse<toml::Reader<>>(R"(messages = { a = "one", b = "two" })");
  check_mapping_reuse<yaml::Reader<>>("messages:\n  a: one\n  b: two\n");
  MessageTable table;
  table.messages->emplace_back("a", "one");
  table.messages->emplace_back("b", "two");
  auto binary = [&]<class Reader, class Writer>() -> void {
    std::string input;
    check(!dump<Writer>(table, input), "mapping fixture construction failed");
    check_mapping_reuse<Reader>(input);
  };
  binary.template operator()<msgpack::Reader<>, msgpack::Writer<>>();
  binary.template operator()<cbor::Reader<>, cbor::Writer<>>();
  binary.template operator()<bson::Reader<>, bson::Writer<>>();
  binary.template operator()<flexbuffers::Reader<>, flexbuffers::Writer<>>();
}

struct Leaf {
  hosq::Field<"number", types::Int64> number;
};

using Child = Elem<scan::object | decode::to<Leaf> | store::assign, encode::value>;

struct Document {
  hosq::Entry<hosq::Key<"child">, Child> child;
};

template <class Writer>
auto wire() -> std::string {
  Document doc;
  *doc.child->number = 7;
  std::string bytes;
  check(hosq::dump<Writer>(doc, bytes).is_ok(), "fixture construction");
  return bytes;
}

template <class R>
void checkpoint(std::string_view input) {
  R r;
  typename R::state_type state;
  r.reset(state, input);
  check(next_token(r, state), "root token");
  check(r.current_token(state).type == TokenType::ObjectBegin, "root opening");
  check(next_token(r, state), "root key");
  const auto parent = state.checkpoint();
  check(next_token(r, state), "inner object");
  check(r.current_token(state).type == TokenType::ObjectBegin, "inner opening");
  check(next_token(r, state), "inner key");
  const auto nested = state.checkpoint();
  check(next_token(r, state), "inner value");
  const auto scalar = r.current_token(state);
  check(scalar.type == TokenType::Scalar, "scalar token");
  check(next_token(r, state), "inner close");
  check(next_token(r, state), "outer close");
  state.rollback(nested);
  check(next_token(r, state), "replayed inner value");
  check(r.current_token(state).offset == scalar.offset, "nested rollback offset");
  state.rollback(parent);
  check(next_token(r, state), "replayed inner object");
  check(r.current_token(state).type == TokenType::ObjectBegin, "parent rollback");
  // Reset while a container is still open, rather than after all frames popped.
  r.reset(state, input);
  check(next_token(r, state), "root after resetting active nested state");
  check(r.current_token(state).type == TokenType::ObjectBegin, "reset root");
}

template <class T>
struct Branch {
  hosq::Field<"child", T> child;
};

// Checkpoint both inside and beyond the dynamic reader's inline capacity.
template <class R>
void deep_checkpoint(std::string_view input, int levels) {
  R reader;
  typename R::state_type state;
  reader.reset(state, input);
  for (int depth = 0; depth < levels; ++depth) {
    check(next_token(reader, state) && reader.current_token(state).type == TokenType::ObjectBegin,
          "deep object opening");
    check(next_token(reader, state), "deep key");
  }
  const auto saved = state.checkpoint();
  check(next_token(reader, state), "deep value");
  state.rollback(saved);
  check(next_token(reader, state) && reader.current_token(state).type == TokenType::Scalar,
        "deep rollback");
}

template <class R, class Shallow, class Dynamic, class Writer>
void exercise() {
  const auto bytes = wire<Writer>();
  const std::string_view truncated(bytes.data(), bytes.size() - 1);
  Document out, partial, too_deep;
  Error error{};
  check(count_allocations([&]() -> auto { error = hosq::detail::parse_value<R>(out, bytes); }) == 0,
        "full typed read allocated");
  check(!error && *out.child->number == 7, "typed output mismatch");
  check(count_allocations([&]() -> auto { checkpoint<R>(bytes); }) == 0,
        "checkpoint or rollback allocated");
  check(count_allocations(
            [&]() -> auto { error = hosq::detail::parse_value<Shallow>(too_deep, bytes); }) == 0,
        "depth error allocated");
  check(error.code == ErrorCode::depth_limit_exceeded && error.path.empty(),
        "expected depth error with no allocating path");
  check(count_allocations(
            [&]() -> auto { error = hosq::detail::parse_value<R>(partial, truncated); }) == 0,
        "malformed input allocated");
  check(error.has_error() && error.path.empty(), "expected malformed-input error");
  using Five = Branch<Branch<Branch<Document>>>;
  std::string common;
  check(hosq::dump<Writer>(Five{}, common).is_ok(), "inline fixture construction");
  check(count_allocations([&]() -> void { deep_checkpoint<Dynamic>(common, 5); }) == 0,
        "common nesting allocated dynamic frames");
  Branch<Branch<Branch<Branch<Five>>>> tree;
  std::string deep;
  check(hosq::dump<Writer>(tree, deep).is_ok(), "deep fixture construction");
  check(count_allocations([&]() -> auto { deep_checkpoint<R>(deep, 9); }) == 0,
        "fixed deep checkpoint allocated");
  check(count_allocations([&]() -> auto { deep_checkpoint<Dynamic>(deep, 9); }) > 0,
        "allocation counter did not see the dynamic frames");
}

void test_static_dom() {
  using Fixed = json::ZeroAllocReader<4>;
  constexpr auto padding = hosq::Document<>::padding_bytes;
  auto padded = []<std::size_t N>(const std::array<char, N>& text) -> auto {
    std::array<char, N - 1 + hosq::Document<>::padding_bytes> buffer{};
    std::copy_n(text.begin(), N - 1, buffer.begin());
    return buffer;
  };
  auto input = padded(std::to_array(R"({"ch\u0069ld":["a long string with a newline\nend",1.25]})"));
  auto replacement = padded(std::to_array("[1,2,3,4]"));
  auto full = padded(std::to_array("[1,2,3,4,5]"));
  auto malformed = padded(std::to_array(R"({"key":"\uD800"})"));
  auto deep = padded(std::to_array("[[[[[]]]]]"));
  std::string large = "[0";
  for (int i = 1; i < 512; ++i) large += ",1";
  large += "]";
  large.resize(large.size() + padding);
  check(count_allocations([&]() -> void {
          hosq::Document<StaticDom<5>> doc{};
          doc.borrow(input, input.size() - padding);
          check(!hosq::parse<Fixed>(doc), "static DOM read");
          check(doc.view()["child"][0] == "a long string with a newline\nend", "static DOM string");
          check(doc.view()["child"][1] == 1.25, "static DOM number");
          doc.borrow(full, full.size() - padding);
          check(hosq::parse<Fixed>(doc).code == ErrorCode::output_too_large && !doc,
                "static DOM overflow");
          doc.borrow(replacement, replacement.size() - padding);
          check(!hosq::parse<Fixed>(doc), "static DOM reuse after failure");
          doc.borrow(malformed, malformed.size() - padding);
          check(hosq::parse<Fixed>(doc).has_error() && !doc, "static DOM invalid string");
          doc.borrow(deep, deep.size() - padding);
          check(hosq::parse<Fixed>(doc).code == ErrorCode::depth_limit_exceeded,
                "static DOM depth limit");
          hosq::Document<StaticDom<512>> short_by_one;
          short_by_one.borrow(large, large.size() - padding);
          check(hosq::parse<Fixed>(short_by_one).code == ErrorCode::output_too_large,
                "integer run must not grow");
          hosq::Document<StaticDom<513>> exact;
          exact.borrow(large, large.size() - padding);
          check(!hosq::parse<Fixed>(exact), "integer run exact fit");
        }) == 0,
        "static DOM allocated");
}

void test_json() {
  using Fixed = json::ZeroAllocReader<8>;
  constexpr std::string_view valid = R"({"ch\u0069ld":{"number":7}})";
  constexpr std::string_view malformed = R"({"ch\u0069ld":{"number":)}})";
  Document doc;
  Error error{};
  check(count_allocations([&]() -> auto { error = hosq::detail::parse_value<Fixed>(doc, valid); }) ==
            0,
        "JSON escaped key allocated");
  check(!error && *doc.child->number == 7, "JSON escaped key mismatch");
  check(count_allocations([&]() -> auto { checkpoint<Fixed>(valid); }) == 0,
        "JSON checkpoint allocated");

  struct Nested {
    hosq::Field<"number", types::Int64> number;
    hosq::Field<"child", Child> child;
  };

  using Row = Elem<scan::object | decode::to<Nested> | store::assign, encode::value>;

  struct Pair {
    Row first;
    Row second;
  };

  for (auto [input, expected] :
       {std::pair{R"([{"number":0,"child":{"number":0}},{"child":{"number":1},"number":2}])",
                  ErrorCode::ok},
        std::pair{R"([{"number":0,"child":{"number":1},"number":2},{}])",
                  ErrorCode::duplicate_member},
        std::pair{R"([{"number":0,"child":{"number":1,"number":2}},{}])",
                  ErrorCode::duplicate_member}}) {
    Pair pair;
    check(count_allocations(
              [&]() -> auto { error = hosq::detail::parse_value<Fixed>(pair, input); }) == 0,
          "per-object write tracking allocated");
    check(error.code == expected, "nested write tracking result");
    if (!error) check(*pair.second->number == 2, "second object value");
  }
  Document partial;
  check(count_allocations(
            [&]() -> auto { error = hosq::detail::parse_value<Fixed>(partial, malformed); }) == 0,
        "JSON malformed input allocated");
  check(error.has_error() && error.path.empty(), "JSON malformed input result");
  check(count_allocations([&]() -> auto {
          error = hosq::detail::parse_value<json::ZeroAllocReader<1>>(partial, valid);
        }) == 0,
        "JSON depth error allocated");
  check(error.code == ErrorCode::depth_limit_exceeded, "JSON depth error");
}

template <class Reader>
void check_native_dom_reuse(std::string_view wire, const char* label) {
  hosq::Document<> doc;
  auto read = [&]() -> void {
    doc.reset();
    doc.assign(wire);
    check(!hosq::parse<Reader>(doc), label);
  };
  read();
  check(count_allocations(read) == 0, label);
}

void test_native_dom_reuse() {
  if constexpr (!hosq::detail::use_fast_paths) return;
  using namespace std::string_view_literals;
  // A generic writer need not produce these encodings. A single nested
  // value used to force an owning retry even on a warmed document.
  check_native_dom_reuse<flexbuffers::Reader<>>(
      "\x02\x01\x02\x03\x04\x02\x05\x04\x2c\x40\x04\x28\x01"sv,
      "FlexBuffers typed and fixed vectors");
  check_native_dom_reuse<cbor::Reader<>>("\x9f\xf9\x3c\0\xd8\x40\x44\x01\x02\x03\x04\xff"sv,
                                         "CBOR indefinite and typed arrays");
  check_native_dom_reuse<msgpack::Reader<>>("\x92\xd8\x01ghijklmnopqrstuv\xd6\xff\0\0\0\x07"sv,
                                            "MessagePack extension and timestamp");
  check_native_dom_reuse<bson::Reader<>>("\x1f\0\0\0\x07i\0abcdefghijkl\x09t\0\0\0\0\0\0\0\0\0\0"sv,
                                         "BSON ObjectId and date");
  check_native_dom_reuse<json::Reader<>>(R"("a long escaped root\n\u2603")", "JSON string root");
  check_native_dom_reuse<toml::Reader<>>("s = \"a\\tb\"\n[[items]]\nx = 0xFE_ED\nt = 2024-02-29\n",
                                         "TOML table and date");
  check_native_dom_reuse<yaml::Reader<>>("a: &a [1, 2]\nx: [*a, !!str 42]", "YAML alias and tag");
}

void test_toml_dom_reuse() {
  if constexpr (!hosq::detail::use_fast_paths) return;
  hosq::Document<> doc;
  auto read = [&](std::string_view input) -> void {
    doc.assign(input);
    check(!hosq::parse<toml::Reader<>>(doc), "TOML DOM read");
    check(doc.view()["messages"]["key.0"] == "hello\nworld", "TOML DOM value");
    doc.reset();
  };
  std::string entries = R"("key.0" = "hello\nworld")";
  for (int i = 1; i < 64; ++i) entries += ", k" + std::to_string(i) + " = 1";
  const auto medium = "messages = {" + entries + "}";
  read(medium);
  check(count_allocations([&]() -> void { read(medium); }) == 0, "TOML DOM key checks allocated");

  for (int i = 64; i < 512; ++i) entries += ", k" + std::to_string(i) + " = 1";
  const auto wide = "messages = {" + entries + "}";
  read(wide);
  check(count_allocations([&]() -> void {
          read(medium);
          read(wide);
        }) == 0,
        "TOML DOM lost key storage across reset");
}

void test_yaml_dom_reuse() {
  if constexpr (!hosq::detail::use_fast_paths) return;
  hosq::Document<> doc;
  std::string input;
  for (int i = 0; i < 300; ++i)
    input += R"(- ["a\tb\\c", 42, "x\u263A", 'one ''two'' three four five six']
)";
  input += "- >-\n  folded words that exceed\n  the inline string capacity\n";
  auto read = [&]() -> void {
    doc.assign(std::string_view(input));
    check(!hosq::parse<yaml::Reader<>>(doc), "YAML DOM read");
    check(doc.view()[299][0] == "a\tb\\c", "YAML escape");
    check(doc.view()[300] == "folded words that exceed the inline string capacity", "YAML fold");
    doc.reset();
  };
  read();
  check(count_allocations(read) == 0, "YAML DOM reuse allocated");
}

void test_special_cbor() {
  constexpr std::array<char, 8> indefinite{
      static_cast<char>(0xbf), static_cast<char>(0x65), 'c', 'h', 'i', 'l', 'd',
      static_cast<char>(0xff)};
  Error error{};
  Document value;
  check(count_allocations([&]() -> auto {
          error = hosq::detail::parse_value<cbor::ZeroAllocReader<4>>(
              value, std::string_view(indefinite.data(), indefinite.size()));
        }) == 0,
        "CBOR indefinite map failure allocated");
  check(error.has_error(), "odd indefinite map must fail");
  cbor::ZeroAllocReader<4> reader;
  decltype(reader)::state_type state;
  constexpr std::string_view max_array = "\x9b\xff\xff\xff\xff\xff\xff\xff\xff";
  reader.reset(state, max_array);
  check(count_allocations([&]() -> auto {
          check(!next_token(reader, state), "unrepresentable CBOR count accepted");
        }) == 0,
        "CBOR oversize count allocated");
}

}  // namespace

auto main() -> int {
  try {
    static_assert(sizeof(hosq::msgpack::Reader<>::PackedCountedFrame) == 8);
    static_assert(sizeof(hosq::cbor::Reader<>::PackedCountedFrame) == 8);
    exercise<hosq::msgpack::Reader<12, hosq::FrameStorage::fixed>, hosq::msgpack::ZeroAllocReader<1>,
             hosq::msgpack::Reader<12>, hosq::msgpack::Writer<>>();
    exercise<hosq::cbor::ZeroAllocReader<12>, hosq::cbor::ZeroAllocReader<1>, hosq::cbor::Reader<12>,
             hosq::cbor::Writer<>>();
    exercise<hosq::bson::ZeroAllocReader<12>, hosq::bson::ZeroAllocReader<1>, hosq::bson::Reader<12>,
             hosq::bson::Writer<>>();
    exercise<hosq::flexbuffers::ZeroAllocReader<12>, hosq::flexbuffers::ZeroAllocReader<1>,
             hosq::flexbuffers::Reader<12>, hosq::flexbuffers::Writer<>>();
    test_special_cbor();
    test_static_dom();
    test_json();
    test_small_projection();
    test_native_dom_reuse();
    test_toml_dom_reuse();
    test_yaml_dom_reuse();
    test_series_reuse();
    test_mapping_reuse();
    test_flexbuffers_writes();
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
