#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <limits>
#include <random>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "../support/cursor_values.hh"
#include "../support/json_tokens.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/hosq.hh"

namespace {

using R = hosq::json::FastReader<>;
using namespace hosq;
namespace t = hosq::types;

// A custom reader keeps its own extension despite exposing a number operation.
struct CustomReader : hosq::test::JsonTokens {
  template <class T, bool Into = false>
  auto read_number(state_type&, T& value) const -> bool {
    value = 999;
    return true;
  }
};

}  // namespace

namespace hosq::ext {

template <>
struct DecodeNumber<CustomReader> {
  template <class T, class Ctx>
  auto operator()(const ScalarView&, const Ctx&) const -> T {
    return 77;
  }
};

}  // namespace hosq::ext

namespace {

template <class T>
void same_number(T a, T b) {
  if constexpr (std::is_floating_point_v<T>) {
    if (std::isnan(a)) {
      EXPECT_TRUE(std::isnan(b));
      return;
    }
    if (a == 0 && b == 0) EXPECT_EQ(std::signbit(a), std::signbit(b));
  }
  EXPECT_EQ(a, b);
}

template <class T, bool Into>
void compare_number(std::string_view input, bool resolve_first) {
  SCOPED_TRACE(std::string(input));
  R reader;
  R::state_type a, b;
  reader.reset(a, input);
  reader.reset(b, input);
  const bool start = reader.next_token(a);
  ASSERT_EQ(start, reader.next_token(b));
  if (!start) return;
  T x = 77, y = 77;
  DecodeContext<T, R> cx{x, reader, a}, cy{y, reader, b};
  if (resolve_first) {
    (void)ext::ScanScalar<R>::resolved(cx);
    (void)ext::ScanScalar<R>::resolved(cy);
  }
  if constexpr (Into) {
    (scan::scalar | decode::detail::number<T> | store::assign).invoke(cx);
    ScalarView view = ext::ScanScalar<R>::resolved(cy);
    auto parsed = decode::detail::NumberImpl<T>{}(view, cy);
    store::detail::AssignImpl{}(parsed, cy);
  } else {
    x = (scan::scalar | decode::detail::number<T>).invoke(cx);
    ScalarView view = ext::ScanScalar<R>::resolved(cy);
    y = decode::detail::NumberImpl<T>{}(view, cy);
  }
  same_number(x, y);
  EXPECT_EQ(reader.error(a).code, reader.error(b).code);
  EXPECT_EQ(reader.error(a).offset, reader.error(b).offset);
  EXPECT_EQ(reader.error(a).detail, reader.error(b).detail);
  EXPECT_EQ(a.current.length, b.current.length);
  EXPECT_EQ(a.pos - a.begin, b.pos - b.begin);
  EXPECT_EQ(reader.next_token(a), reader.next_token(b));
  EXPECT_EQ(reader.current_token(a).type, reader.current_token(b).type);
  EXPECT_EQ(reader.error(a).code, reader.error(b).code);
}

TEST(ReaderNumberView, NativeStringMatchesGenericResolution) {
  struct Row {
    hosq::Field<"id", types::Int64> id;
    hosq::Field<"name", cursor_test::Text> name;
  };

  auto check = [](std::string_view input, std::string_view expected, bool valid) -> auto {
    SCOPED_TRACE(input);
    Row generic, native;
    const auto a = hosq::detail::parse_value<hosq::test::JsonTokens>(generic, input);
    const auto b = hosq::detail::parse_value<R>(native, input);
    EXPECT_EQ(a.code, b.code);
    EXPECT_EQ(a.offset, b.offset);
    EXPECT_EQ(a.is_ok(), valid);
    if (valid) {
      EXPECT_EQ(*native.name, expected);
      EXPECT_EQ(*native.name, *generic.name);
      EXPECT_EQ(*native.id, *generic.id);
    }
  };
  check(R"({"id":17,"name":"plain"})", "plain", true);
  Row escaped_key;
  ASSERT_TRUE(hosq::detail::parse_value<R>(escaped_key, R"({"n\u0061me":"x\ny","id":17})").is_ok());

  EXPECT_EQ(*escaped_key.name, "x\ny");
  check(R"({"name":"観測 α \" \\ \/\b\f\n\r\t","id":17})", "観測 α \" \\ /\b\f\n\r\t", true);
  check(R"({"id":17,"name":"\u0000\u20AC\uD83D\uDE00"})", std::string_view("\0€😀", 8), true);
  for (const auto body :
       {R"(bad\x)", R"(\ucafe\u12g4)", R"(\ude00)", R"(\ud83d\u0041)", R"(\ud83d)", "\x01",
        "\xf4\x90\x80\x80", "\xed\xa0\x80", "\xc0\x80", "\xf0\x80\x80", "\x80"}) {
    check(std::string(R"({"id":17,"name":")") + body + R"("})", "", false);
    check(std::string(R"({"name":")") + body + R"(","id":17})", "", false);
  }
  check(R"({"id":17,"name":"text\")", "", false);
  for (std::size_t n = 367; n < 393; ++n) {
    const auto a = std::string(n, 'x');
    const auto b = std::string(3 * n, 'y');
    check(R"({"name":")" + a + R"(\uD83D\uDE00\n)" + b + R"(","id":17})", a + "😀\n" + b, true);
  }
}

template <class Reader>
void json_binary64_literals() {
  struct Mixed {
    hosq::Field<"ratio", types::Float64> ratio;
    hosq::Field<"samples", cursor_test::List<t::Float64>> samples;
  };

  for (const auto source :
       {R"({"ratio":-0,"samples":[1,-2.5,3e2,9007199254740993,18446744073709551616]})",
        R"({"samples":[1,-2.5,3e2,9007199254740993.0,18446744073709551616],"ratio":-0.0})"}) {
    Mixed row;
    const auto err = hosq::detail::parse_value<Reader>(row, source);
    ASSERT_TRUE(err.is_ok()) << err.detail;

    EXPECT_EQ(*row.ratio, 0.0);
    EXPECT_TRUE(std::signbit(*row.ratio));

    EXPECT_EQ(*row.samples,
              (std::vector<double>{1, -2.5, 300, 9007199254740992.0, 18446744073709551616.0}));
  }
  for (std::string_view invalid : {"01", "-01", "+1", "1.", ".125", "1e", "1e+", "1a", "NaN",
                                   "Infinity", "true", "null", R"("1")", "1e309", "1e-999"}) {
    SCOPED_TRACE(invalid);
    t::Float64 scalar;
    EXPECT_FALSE(hosq::detail::parse_value<Reader>(scalar, invalid).is_ok());
    Mixed row;
    EXPECT_FALSE(hosq::detail::parse_value<Reader>(row, std::string(R"({"samples":[0,)") +
                                                            std::string(invalid) + R"(],"ratio":1})")
                     .is_ok());
  }
  t::Float64 scalar;
  EXPECT_EQ(hosq::detail::parse_value<Reader>(scalar, "1e400").code, ErrorCode::out_of_range);
  t::Float32 narrower;
  EXPECT_EQ(hosq::detail::parse_value<Reader>(narrower, "1").code, ErrorCode::type_mismatch);
}

TEST(ReaderNumberView, NestedNumericArraysUseLocalLengths) {
  struct Shape {
    hosq::Field<"id", t::Int64> id;
    hosq::Field<"points", cursor_test::List<cursor_test::List<t::Float64>>> points;
  };

  std::string input = R"({"id":7,"points":[[],[1.5, -2], [3)";
  input.append(128, ' ');
  input += ",4,5]";
  for (int i = 0; i < 2048; ++i) input += ",[12.5,-1.25]";
  input += "]}";

  Shape shape;
  ASSERT_TRUE(hosq::detail::parse_value<R>(shape, input).is_ok());
  const auto& points = *shape.points;
  ASSERT_EQ(points.size(), 2051u);
  EXPECT_TRUE(points.front().empty());
  ASSERT_EQ(points[1].size(), 2u);
  EXPECT_EQ(points[1][1], -2);
  // A short pair must not reserve thousands of slots for the rest of the file.
  if constexpr (detail::use_fast_paths) {
    EXPECT_LT(points[1].capacity(), 64u);
  }
  ASSERT_EQ(points[2].size(), 3u);
  EXPECT_EQ(points[2][2], 5);
  ASSERT_EQ(points.back().size(), 2u);
  EXPECT_EQ(points.back()[1], -1.25);

  Shape malformed;
  EXPECT_FALSE(hosq::detail::parse_value<R>(malformed, R"({"id":7,"points":[[1,2],[3,]]})").is_ok());
}

TEST(ReaderNumberView, JsonFloat64UsesOneNumberGrammar) {
  json_binary64_literals<hosq::test::JsonTokens>();
  json_binary64_literals<R>();
}

TEST(ReaderNumberView, TypedObjectNumbersMatchTokensAcrossLookaheadBoundary) {
  struct Row {
    Field<"ok", t::Bool> ok;
    Field<"id", t::Int64> id;
    Field<"x", t::Float64> x;
  };

  auto check = [](std::string input) -> void {
    SCOPED_TRACE(input);
    Row expected, actual;
    const auto a = hosq::detail::parse_value<hosq::test::JsonTokens>(expected, input);
    const auto b = hosq::detail::parse_value<R>(actual, input);
    ASSERT_EQ(a.code, b.code);
    EXPECT_EQ(a.offset, b.offset);
    if (a.is_ok()) {
      EXPECT_EQ(*actual.ok, *expected.ok);
      EXPECT_EQ(*actual.id, *expected.id);
      same_number(*actual.x, *expected.x);
    }
  };
  for (int n : {0, 1, 2, 8, 16, 17, 18, 19, 20, 21, 32}) {
    const auto tail = std::string(n, ' ') + "}";
    for (auto x : {"-0", "0.00012345", "1234567.12345678", "1234567.123456789", "1e-20", "01", "1.",
                   "1e+", "0.3x"}) {
      check(std::string(R"({"ok":false,"id":-1,"x":)") + x + tail);
    }
    for (auto id : {"0", "-1", "-9223372036854775808", "9223372036854775808", "-01", "42x"}) {
      check(std::string(R"({"ok":true, "x":-0.0,"id":)") + id + tail);
    }
  }
}

#if defined(FE_DOWNWARD) && defined(FE_UPWARD) && defined(FE_TOWARDZERO)
TEST(ReaderNumberView, ShortDecimalUsesBackendRoundingInTypedFields) {
  struct Row {
    hosq::Field<"x", types::Float64> x;
  };

  std::fenv_t saved;
  ASSERT_EQ(std::fegetenv(&saved), 0);
  for (int mode : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    if (std::fesetround(mode) != 0) continue;
    Row row;
    const auto error = hosq::detail::parse_value<R>(row, R"({"x":0.1})");
    Dom dom;
    const auto dom_error = hosq::detail::parse_value<R>(dom, R"({"x":0.1})");
    constexpr std::string_view text = "0.1";
    double expected{};
    const auto result =
        detail::number_from_chars<double, true>(text.data(), text.data() + text.size(), expected);
    ASSERT_EQ(std::fesetenv(&saved), 0);
    ASSERT_TRUE(error.is_ok());
    ASSERT_EQ(result.ec, std::errc{});
    EXPECT_EQ(*row.x, expected);
    ASSERT_TRUE(dom_error.is_ok());
    EXPECT_EQ(dom.view()["x"], expected);
  }
}
#endif

void compare_projected_double(std::string_view input) {
  const char* first = input.data();
  const char* end = first + input.size();
  const char *a = nullptr, *b = nullptr;
  double expected{}, actual{};
  const bool ok = R::try_parse_typed_number<double, true>(first, end, expected, a);
  const bool projected =
      ext::json_direct_detail::projected_number<R, double, true>(first, end, actual, b);
  ASSERT_EQ(projected, ok) << input;
  if (!ok) return;
  EXPECT_EQ(a, b) << input;
  EXPECT_EQ(actual, expected) << input;
  EXPECT_EQ(std::signbit(actual), std::signbit(expected)) << input;
}

TEST(ReaderNumberView, ProjectedFractionWidthsAndTerminators) {
  for (auto prefix : {"0.", "-0.", "99999999.", "-9999999."}) {
    for (int n = 0; n <= 9; ++n) {
      for (auto suffix : {",", "]", " ", "}", "e-2,", "E+2]", "e+", "x", "."}) {
        const auto number = std::string(prefix) + std::string(n, '9') + suffix;
        compare_projected_double(number + "12345678901234567890");
      }
    }
  }
  compare_projected_double("-0.0000000,123456789");
  compare_projected_double("0.0000001,123456789");
}

TEST(ReaderNumberView, PreservesValuesErrorsCacheAndPartialWrites) {
  for (std::string_view input : {"0",
                                 "-0",
                                 "42",
                                 "-42",
                                 "01",
                                 "1.25",
                                 "-1.25e-3",
                                 "1e309",
                                 "1e-999",
                                 "18446744073709551615",
                                 "18446744073709551616",
                                 "-9223372036854775808",
                                 "-9223372036854775809",
                                 "1e+",
                                 "1xyz",
                                 "-",
                                 "null",
                                 "true",
                                 "nan",
                                 "-inf",
                                 "{}",
                                 "[]",
                                 "\"123\"",
                                 "\"-0\"",
                                 "\"1.25\"",
                                 "\"\"",
                                 "\"123",
                                 R"("123\"")",
                                 R"("1\u0032")",
                                 "123,",
                                 "123:",
                                 "123 "}) {
    for (bool resolved : {false, true}) {
      compare_number<int64_t, false>(input, resolved);
      compare_number<uint64_t, false>(input, resolved);
      compare_number<double, false>(input, resolved);
      compare_number<int64_t, true>(input, resolved);
      compare_number<uint64_t, true>(input, resolved);
      compare_number<double, true>(input, resolved);
    }
  }
}

TEST(ReaderNumberView, KeepsCustomNumberExtension) {
  using CustomCtx = DecodeContext<int, CustomReader>;
  CustomReader reader;
  CustomReader::state_type state;
  reader.reset(state, "123");
  ASSERT_TRUE(reader.next_token(state));
  int value = 0;
  CustomCtx ctx{value, reader, state};
  EXPECT_EQ((scan::scalar | decode::detail::number<int>).invoke(ctx), 77);
}

TEST(ReaderNumberView, SpecializedExecutionRetainsFollowingMismatchAndStorageSteps) {
  using Value = Elem<scan::scalar | decode::detail::number<int> |
                         match::predicate<[](int) -> auto { return true; }> | store::assign,
                     noop_encoder>;

  cursor_test::List<types::Variant<Value>> value;

  EXPECT_TRUE(hosq::detail::decode_into<R>(value, "[123]").is_ok());
  EXPECT_EQ(std::get<0>(value->at(0)), 123);
}

auto scalar_string_end(const char* p, const char* end) -> const char* {
  while (p < end) {
    if (*p == '"') return p;
    if (*p == '\\') {
      if (end - p < 2) return end;
      p += 2;
    } else
      ++p;
  }
  return end;
}

TEST(ReaderNumberView, BlockStringScanMatchesScalarAtEveryBoundary) {
  // Fixed seed keeps this regression corpus reproducible.
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937 random(20260907);
  for (int offset = 0; offset < 32; ++offset) {
    for (int length = 0; length < 129; ++length) {
      std::string buffer(offset, 'x');
      for (int i = 0; i < length; ++i) {
        unsigned n = random() % 16;
        buffer += n == 0 ? '"' : n == 1 ? '\\' : static_cast<char>(random() % 256);
      }
      const char* begin = buffer.data() + offset;
      const char* end = buffer.data() + buffer.size();
      EXPECT_EQ(R::string_end(begin, end), scalar_string_end(begin, end));
    }
  }
  for (int length = 0; length < 256; ++length) {
    std::string text(length, 'a');
    text += R"(\"tail")";
    EXPECT_EQ(R::string_end(text.data(), text.data() + text.size()), text.data() + text.size() - 1);
  }
}

template <class T>
void compare_integer_parser(std::string_view input) {
  T actual = 77, expected = 77;
  auto a = R::parse_number(input.data(), input.data() + input.size(), actual);
  auto b = std::from_chars(input.data(), input.data() + input.size(), expected);
  EXPECT_EQ(a.ec, b.ec);
  EXPECT_EQ(a.ptr - input.data(), b.ptr - input.data());
  EXPECT_EQ(actual, expected);
}

TEST(ReaderNumberView, GroupedIntegerParserMatchesFromChars) {
  // Fixed seed keeps this regression corpus reproducible.
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937_64 random(20260908);
  for (int i = 0; i < 10000; ++i) {
    std::string number = std::to_string(random());
    if (i % 2) number = "-" + number;
    if (i % 3 == 0) number += std::to_string(random());
    if (i % 5 == 0) number += ".123";
    compare_integer_parser<int64_t>(number);
    compare_integer_parser<uint64_t>(number);
    compare_integer_parser<int32_t>(number);
    compare_integer_parser<uint32_t>(number);
    compare_integer_parser<int16_t>(number);
    compare_integer_parser<uint8_t>(number);
  }
  for (std::size_t zeroes : {0, 1, 7, 8, 16, 24, 64}) {
    const std::string prefix(zeroes, '0');
    for (const char* tail :
         {"1", "18446744073709551615", "18446744073709551616", "9223372036854775808"}) {
      compare_integer_parser<uint64_t>(prefix + tail);
      compare_integer_parser<int64_t>("-" + prefix + tail);
    }
  }
  for (int position = 0; position < 8; ++position) {
    for (int byte = 0; byte < 256; ++byte) {
      std::string number = "12345678";
      number[position] = static_cast<char>(byte);
      compare_integer_parser<uint64_t>(number);
      compare_integer_parser<int32_t>(number);
    }
  }
}

#if defined(__unix__) || defined(__APPLE__)
TEST(ReaderNumberView, ScannersDoNotReadIntoGuardPage) {
  const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  void* memory = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  auto* edge = static_cast<char*>(memory) + page;
  ASSERT_EQ(mprotect(edge, page, PROT_NONE), 0);
  for (int length = 0; length < 129; ++length) {
    char* start = edge - length;
    std::memset(start, 'a', length);
    EXPECT_EQ(R::string_end(start, edge), edge);
    if (length) {
      edge[-1] = '"';
      EXPECT_EQ(R::string_end(start, edge), edge - 1);
      edge[-1] = '\\';
      EXPECT_EQ(R::string_end(start, edge), edge);
    }
    std::memset(start, '1', length);
    compare_integer_parser<uint64_t>(std::string_view(start, length));
    if (length >= 10) {
      std::string_view("0.1234567,").copy(start, 10);
      compare_projected_double({start, static_cast<std::size_t>(length)});
    }
  }
  EXPECT_EQ(munmap(memory, page * 2), 0);
}
#endif

TEST(ReaderNumberView, SkippingTruncatedStringsIsBounded) {
  using Value = Elem<scan::object | decode::skip, noop_encoder>;
  for (std::string_view input : {R"({"a":")", R"({"a":"abc)", R"({"a":"abc\)"}) {
    Value value;
    EXPECT_EQ(hosq::detail::decode_into<R>(value, input).code, ErrorCode::unexpected_eof);
  }
}

TEST(ReaderNumberView, ProvenPositionsRetainSyntaxErrors) {
  R reader;
  for (std::string_view input : {"", "1", "[]", "{}", "{\"a\":1}", "{\"a\":[]}", R"({"a":"text"})",
                                 "{\"a\" 1}", "{\"a\":", "{\"a\""}) {
    SCOPED_TRACE(std::string(input));
    R::state_type a, b;
    reader.reset(a, input);
    reader.reset(b, input);
    bool ok = reader.next_token<ReadPosition::value>(a);
    EXPECT_EQ(ok, reader.next_token(b));
    EXPECT_EQ(reader.error(a).code, reader.error(b).code);
    EXPECT_EQ(reader.error(a).offset, reader.error(b).offset);
    if (!ok || a.current.type != TokenType::ObjectBegin) continue;
    ok = reader.next_token(a);
    EXPECT_EQ(ok, reader.next_token(b));
    if (!ok || a.current.type != TokenType::Scalar) continue;
    EXPECT_EQ(reader.next_token<ReadPosition::member_value>(a), reader.next_token(b));
    EXPECT_EQ(reader.error(a).code, reader.error(b).code);
    EXPECT_EQ(reader.error(a).offset, reader.error(b).offset);
    EXPECT_EQ(reader.error(a).detail, reader.error(b).detail);
    EXPECT_EQ(a.current.type, b.current.type);
    EXPECT_EQ(a.pos - a.begin, b.pos - b.begin);
  }
}

TEST(ReaderNumberView, FollowingMismatchLeavesStorageUntouched) {
  constexpr auto pipeline = scan::scalar | decode::detail::number<int> |
                            match::predicate<[](int x) -> auto { return x == 123; }> | store::assign;
  R reader;
  R::state_type state;
  int value = 77;
  DecodeContext<int, R> ctx{value, reader, state};
  reader.reset(state, "124");
  ASSERT_TRUE(reader.next_token(state));
  static_assert(std::same_as<decltype(pipeline.invoke(ctx)), MatchResult<void>>);
  EXPECT_FALSE(pipeline.invoke(ctx).matched());
  EXPECT_EQ(value, 77);
  reader.reset(state, "123");
  ASSERT_TRUE(reader.next_token(state));
  EXPECT_TRUE(pipeline.invoke(ctx).matched());
  EXPECT_EQ(value, 123);
}

TEST(ReaderNumberView, SkippedScalarCachesLengthForNextToken) {
  for (std::string_view input : {"[12345,7]", R"(["abc\"def",7])", "[\"\",7]"}) {
    R reader;
    R::state_type state;
    reader.reset(state, input);
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.next_token(state));
    ASSERT_TRUE(reader.resolve_skip(state));
    EXPECT_NE(state.current.length, unresolved_length);
    auto position = state.pos;
    ASSERT_TRUE(reader.resolve_skip(state));
    EXPECT_EQ(position, state.pos);
    ASSERT_TRUE(reader.next_token(state));
    EXPECT_EQ(input[state.current.offset], '7');
  }
}

}  // namespace
