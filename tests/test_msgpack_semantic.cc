#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hosq/detail/byte_data.hh"
#include "hosq/format/msgpack/reader.hh"
#include "hosq/format/msgpack/writer.hh"
#include "hosq/hosq.hh"
#include "hosq/types.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;
using EC = ErrorCode;

auto msgpack_octets(std::initializer_list<unsigned> bytes) -> std::string {
  std::string result;
  for (unsigned byte : bytes) result += static_cast<char>(byte);
  return result;
}

TEST(MessagePackReader, FixstrProjectionResumesAtFirstUnconsumedKey) {
  struct Doc {
    hosq::Field<"a", cursor_test::Text> a;
    hosq::Field<"key", types::Int<int>> key;
  };

  const auto first = msgpack_octets({0xa1, 'a', 0xa1, 'v'});
  const auto fix = msgpack_octets({0xa3, 'k', 'e', 'y', 7});
  const auto str8 = msgpack_octets({0xd9, 3, 'k', 'e', 'y', 7});
  for (const auto& rest : {fix, str8}) {
    for (const auto& bytes : {first + rest, rest + first}) {
      Doc doc;
      ASSERT_FALSE(
          hosq::detail::parse_value<msgpack::Reader<>>(doc, msgpack_octets({0x82}) + bytes));
      EXPECT_EQ((*doc.a), "v");
      EXPECT_EQ((*doc.key), 7);
    }
  }
  // Same initial byte and length are not a full match. Neither a truncated
  // key nor a duplicate following a successfully consumed member can pass.
  for (const auto& tail :
       {msgpack_octets({0xa3, 'k', 'e', 'z', 7}), msgpack_octets({0xa3, 'k', 'e'}), first}) {
    Doc doc;
    EXPECT_TRUE(
        hosq::detail::parse_value<msgpack::Reader<>>(doc, msgpack_octets({0x82}) + first + tail));
  }
}

TEST(MessagePackReader, OwnedStringValidatesBeforePublishingAndReportsSourceOffset) {
  struct Doc {
    hosq::Field<"s", cursor_test::Text> s;
  };

  const auto prefix = msgpack_octets({0x81, 0xa1, 's', 0xd9, 96});
  std::string text(96, 'x');
  text.replace(63, 3, "\xe8\xa6\xb3");
  Doc good;
  ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(good, prefix + text));
  EXPECT_EQ((*good.s), text);

  // A continuation crossing a SIMD block still reports its input offset.
  text[64] = '!';
  Doc bad;
  const auto err = hosq::detail::parse_value<msgpack::Reader<>>(bad, prefix + text);
  EXPECT_EQ(err.code, EC::invalid_utf8);
  EXPECT_EQ(err.offset, prefix.size() + 64);
  // Only assert rollback at the native probe: the destination as a whole is
  // unspecified once the public parse has failed.
  Doc probe;
  auto& slot = hosq::detail::EntryAccess::value_elem(probe.s);
  const auto scalar = prefix.substr(3) + text;
  const auto* p = ::hosq::detail::byte_data(scalar.data());
  EXPECT_FALSE(
      ext::EntryInput<msgpack::Reader<>>::try_decode_local(slot, p, p + scalar.size(), 1, nullptr));
  EXPECT_TRUE(slot.value().empty());
}

TEST(MessagePackReader, DoubleArraySpanPreservesWidthsMarkersAndTailBounds) {
  const auto f32 = msgpack_octets({0xca, 0xbf, 0x80, 0, 0});
  const auto f64 = msgpack_octets({0xcb, 0x40, 0, 0, 0, 0, 0, 0, 0});
  const auto verify = [](const std::string& wire, std::size_t size) -> auto {
    const auto* start = ::hosq::detail::byte_data(wire.data());
    const auto* p = start;
    const auto* q = start;
    auto got = std::vector<double>{0, 0, 0};
    auto ref = got;
    const bool result = msgpack::detail::read_double_vector(p, start + size, got);
    bool expected = true;
    for (auto& v : ref) {
      if (!msgpack::detail::read_double_local(q, start + size, v)) {
        expected = false;
        break;
      }
    }
    EXPECT_EQ(result, expected);
    EXPECT_EQ(p, q);
    EXPECT_EQ(got, ref);
  };
  for (auto wire :
       {f32 + f64 + f32, f64 + f64 + f64, f64 + f32 + f64, f64 + msgpack_octets({0xc3}) + f64}) {
    wire.append(16, 'x');  // Test both sides of the full-span proof.
    for (std::size_t size = 0; size <= wire.size(); ++size) verify(wire, size);
  }
}

TEST(MessagePackReader, LocalIntegerWidthsAndTruncation) {
  const std::array<std::pair<std::string, std::int64_t>, 10> cases{{
      {msgpack_octets({0x7f}), 127},
      {msgpack_octets({0xe0}), -32},
      {msgpack_octets({0xcc, 0xff}), 255},
      {msgpack_octets({0xcd, 0xff, 0xff}), 65535},
      {msgpack_octets({0xce, 0xff, 0xff, 0xff, 0xff}), 4294967295LL},
      {msgpack_octets({0xcf, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}),
       std::numeric_limits<std::int64_t>::max()},
      {msgpack_octets({0xd0, 0x80}), -128},
      {msgpack_octets({0xd1, 0x80, 0x00}), -32768},
      {msgpack_octets({0xd2, 0x80, 0x00, 0x00, 0x00}), std::numeric_limits<std::int32_t>::min()},
      {msgpack_octets({0xd3, 0x80, 0, 0, 0, 0, 0, 0, 0}), std::numeric_limits<std::int64_t>::min()},
  }};
  for (const auto& [bytes, expected] : cases) {
    const auto* start = ::hosq::detail::byte_data(bytes.data());
    const auto* p = start;
    std::int64_t value = 42;
    ASSERT_TRUE(msgpack::detail::read_int_local(p, start + bytes.size(), value));
    EXPECT_EQ(value, expected);
    EXPECT_EQ(p, start + bytes.size());
    for (std::size_t n = 0; n < bytes.size(); ++n) {
      p = start;
      value = 42;
      EXPECT_FALSE(msgpack::detail::read_int_local(p, start + n, value));
      EXPECT_EQ(value, 42);
      EXPECT_EQ(p, start);
    }
  }

  const auto wide = msgpack_octets({0xcf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff});
  const auto* p = ::hosq::detail::byte_data(wide.data());
  const auto* end = p + wide.size();
  std::int64_t signed_out = 0;
  EXPECT_FALSE(msgpack::detail::read_int_local(p, end, signed_out));
  EXPECT_EQ(p, ::hosq::detail::byte_data(wide.data()));
  std::uint64_t unsigned_out = 0;
  EXPECT_TRUE(msgpack::detail::read_int_local(p, end, unsigned_out));
  EXPECT_EQ(unsigned_out, std::numeric_limits<std::uint64_t>::max());
}

TEST(MessagePackReader, ShuffledTypedVectorsPreserveSizesAndBounds) {
  struct Payload {
    hosq::Field<"label", cursor_test::Text> label;
    hosq::Field<"values", cursor_test::List<types::Int32>> values;
  };

  for (const auto length : {0U, 1U, 15U, 16U, 33U}) {
    const auto prefix =
        msgpack_octets({0x82, 0xa6}) + "values" +
        (length <= 15 ? msgpack_octets({0x90 + length}) : msgpack_octets({0xdc, 0, length}));
    std::string encoded = prefix;
    std::vector<std::int32_t> expected;
    for (unsigned i = 0; i < length; ++i) {
      if (i % 2 == 0) {
        encoded += msgpack_octets({0xd1, 0xfe, 0xc3});
        expected.push_back(-317);
      } else {
        encoded += msgpack_octets({0xcd, 0x80, 0x01});
        expected.push_back(32769);
      }
    }
    encoded += msgpack_octets({0xa5}) + "label" + msgpack_octets({0xa1}) + "x";
    Payload decoded;
    ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(decoded, encoded));
    EXPECT_EQ(*decoded.values, expected);
    EXPECT_EQ(*decoded.label, "x");
  }
  const auto out_of_range =
      msgpack_octets({0x81, 0xa6}) + "values" + msgpack_octets({0x91, 0xce, 0x80, 0, 0, 0});
  Payload decoded;
  EXPECT_EQ(hosq::detail::parse_value<msgpack::Reader<>>(decoded, out_of_range).code,
            EC::out_of_range);
}

TEST(MessagePackReader, LargeTypedArrayHasSameValuesAndTypeErrors) {
  struct Payload {
    hosq::Field<"values", cursor_test::List<types::Int32>> values;
  };

  constexpr std::size_t count = (std::size_t{1024} * 1024 / sizeof(std::int32_t)) + 1;
  const auto prefix = msgpack_octets({0x81, 0xa6}) + "values" + msgpack_octets({0xdd, 0, 4, 0, 1});
  auto input = prefix + std::string(count, '\x01');
  Payload decoded;
  ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(decoded, input));
  ASSERT_EQ(decoded.values->size(), count);
  EXPECT_EQ(decoded.values->front(), 1);
  EXPECT_EQ(decoded.values->back(), 1);

  input[prefix.size()] = static_cast<char>(0xc3);
  Payload wrong_type;
  EXPECT_EQ(hosq::detail::parse_value<msgpack::Reader<>>(wrong_type, input).code, EC::type_mismatch);
}

struct ObserveMsgpackArrayValue {
  static inline std::vector<int> values;

  auto operator()(int x) const -> int {
    ObserveMsgpackArrayValue::values.push_back(x);
    return x;
  }
};

TEST(MessagePackReader, PreboundedIntArraysKeepValidationAndCustomSteps) {
  struct Typed {
    hosq::Field<"label", cursor_test::Text> label;
    hosq::Field<"values", cursor_test::List<types::Int32>> values;
  };

  using ObserveItem = decltype(scan::scalar | decode::integer<int> | step<ObserveMsgpackArrayValue>);

  struct Custom {
    hosq::Field<"label", cursor_test::Text> label;
    hosq::Entry<
        hosq::Key<"values">,
        Elem<scan::array | decode::detail::collect<ObserveItem{}> | store::assign, encode::value>>
        values;
  };

  const auto prefix = msgpack_octets({0x82, 0xa6}) + "values";
  const auto label = msgpack_octets({0xa5}) + "label";
  const auto padded = label + msgpack_octets({0xd9, 80}) + std::string(80, 'x');
  const auto input =
      prefix + msgpack_octets({0x96, 0x7f, 0xff, 0xcd, 0x80, 0, 0xd1, 0x80, 0,    0xd2, 0x80, 0,
                               0,    0,    0xd3, 0,    0,    0, 0,    0x7f, 0xff, 0xff, 0xff});
  const std::vector<int> expected{
      127, -1, 32768, -32768, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()};
  for (const auto& footer : {padded, label + msgpack_octets({0xa0})}) {
    // One input's trailing label gives enough wire budget for every integer;
    // the shorter one exercises the checked loop instead.
    Typed typed;
    ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(typed, input + footer));
    EXPECT_EQ(*typed.values, expected);
    Custom custom;
    ObserveMsgpackArrayValue::values.clear();
    ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(custom, input + footer));
    EXPECT_EQ(*custom.values, expected);
    EXPECT_EQ(ObserveMsgpackArrayValue::values, expected);
  }
  for (const auto& [element, code] : {
           std::pair{msgpack_octets({0xc3}), EC::type_mismatch},
           std::pair{msgpack_octets({0xce, 0x80, 0, 0, 0}), EC::out_of_range},
           std::pair{msgpack_octets({0xc1}), EC::invalid_type_marker},
       }) {
    const auto invalid = prefix + msgpack_octets({0x92, 1}) + element + padded;
    Typed typed;
    const auto error = hosq::detail::parse_value<msgpack::Reader<>>(typed, invalid);
    EXPECT_EQ(error.code, code);
    EXPECT_NE(error.offset, 0ul);
  }
  Typed typed;
  const auto truncated = prefix + msgpack_octets({0x92, 1, 0xd3, 0, 1});
  EXPECT_EQ(hosq::detail::parse_value<msgpack::Reader<>>(typed, truncated).code, EC::unexpected_eof);
}

// NOLINTNEXTLINE(modernize-use-trailing-return-type)
TEST(MessagePackReader, TypedIntArrayDeclineRestoresDestinationAndOffset) {
  using FastInput = hosq::ext::EntryInput<msgpack::Reader<>>;
  using Item = types::Int32;
  cursor_test::List<Item> assign;
  using Once = hosq::Field<"values", cursor_test::List<Item>>;
  Once field;
  auto& once = hosq::detail::EntryAccess::value_elem(field);
  const auto probe = [](auto& dest, const std::string& bytes, bool success,
                        std::size_t consumed) -> void {
    const std::vector<unsigned char> octets(bytes.begin(), bytes.end());
    const auto* first = octets.data();
    const auto* p = first;
    EXPECT_EQ(FastInput::try_decode_local(dest, p, first + bytes.size(), 1, nullptr), success);
    EXPECT_EQ(p, first + consumed);
  };
  const auto good = msgpack_octets({0x93, 0x7f, 0xff, 0xcd, 0x80, 0x01});
  const auto wrong_type = msgpack_octets({0x93, 1, 2, 0xc3});
  const auto overflow = msgpack_octets({0x93, 1, 2, 0xce, 0x80, 0, 0, 0});
  const auto truncated = msgpack_octets({0x93, 1, 2, 0xd3, 0x80});
  for (const auto& bad : {wrong_type, overflow, truncated}) {
    for (const bool padded : {false, true}) {
      if (padded && bad == truncated) continue;
      auto input = bad;
      if (padded) input.append(34, 'x');
      probe(once, input, false, 0);
      EXPECT_TRUE(once.value().empty());
      const auto* first = assign.value().data();
      probe(assign, input, false, 0);
      EXPECT_EQ(assign.value().data(), first);
      EXPECT_EQ(assign.value().capacity(), 0u);
      EXPECT_TRUE(assign.value().empty());
    }
  }
  probe(assign, good, true, good.size());
  EXPECT_EQ(assign.value(), (std::vector<std::int32_t>{127, -1, 32769}));
  assign.value().reserve(14);
  const auto cap = assign.value().capacity();
  auto* buffer = assign.value().data();
  probe(assign, wrong_type, false, 0);
  EXPECT_EQ(assign.value().capacity(), cap);
  EXPECT_EQ(assign.value().data(), buffer);
  assign.value().assign({3, 4, 5});
  probe(assign, overflow, false, 0);
  EXPECT_EQ(assign.value(), (std::vector<std::int32_t>{3, 4, 5}));
  EXPECT_EQ(assign.value().capacity(), cap);
  EXPECT_EQ(assign.value().data(), buffer);
  probe(assign, good, true, good.size());
  EXPECT_EQ(assign.value(), (std::vector<std::int32_t>{127, -1, 32769}));
  std::vector<std::int32_t> expected_capacity;
  expected_capacity.resize(3);
  EXPECT_EQ(assign.value().capacity(), expected_capacity.capacity());
  probe(once, good, true, good.size());
  const auto& slot = once.value();
  ASSERT_EQ(slot.size(), 3u);
  const auto once_cap = slot.capacity();
  const auto* const once_data = slot.data();
  probe(once, overflow, false, 0);
  EXPECT_EQ(slot, (std::vector<std::int32_t>{127, -1, 32769}));
  EXPECT_EQ(slot.data(), once_data);
  EXPECT_EQ(slot.capacity(), once_cap);
}

TEST(MessagePackReader, TypedInt64UsesFullRangeAndReplaysMalformedElements) {
  struct Record {
    hosq::Field<"values", cursor_test::List<types::Int64>> values;
  };

  const auto prefix = msgpack_octets({0x81, 0xa6}) + std::string("values");
  const auto min64 = msgpack_octets({0xd3, 0x80, 0, 0, 0, 0, 0, 0, 0});
  const auto max64 = msgpack_octets({0xcf, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff});
  const auto wide_record = prefix + msgpack_octets({0x94, 0x7f, 0xff}) + min64 + max64;
  Record out;
  ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(out, wide_record));

  const std::vector<std::int64_t> expected{127, -1, std::numeric_limits<std::int64_t>::min(),
                                           std::numeric_limits<std::int64_t>::max()};
  EXPECT_EQ((*out.values), expected);

  const auto overflow = msgpack_octets({0xcf, 0x80, 0, 0, 0, 0, 0, 0, 0});
  const auto over_doc = prefix + msgpack_octets({0x92, 1}) + overflow;
  Record invalid;
  EXPECT_EQ(hosq::detail::parse_value<msgpack::Reader<>>(invalid, over_doc).code, EC::out_of_range);
  const auto truncated = prefix + msgpack_octets({0x92, 1}) + min64.substr(0, 8);
  EXPECT_EQ(hosq::detail::parse_value<msgpack::Reader<>>(invalid, truncated).code,
            EC::unexpected_eof);
}

TEST(MessagePackReader, CollectHintKeepsWireErrorsAndDynamicSizes) {
  using Item = decltype(scan::scalar | decode::detail::number<int>);

  struct Payload {
    hosq::Field<"label", cursor_test::Text> label;
    hosq::Entry<hosq::Key<"values">,
                Elem<scan::array | decode::detail::collect<Item{}> | store::assign, encode::value>>
        values;
  };

  const auto prefix = msgpack_octets({0x82, 0xa6}) + "values";
  const auto label = msgpack_octets({0xa5}) + "label" + msgpack_octets({0xa0});
  Payload payload;
  const auto valid = prefix + msgpack_octets({0x93, 0x01, 0x02, 0x03}) + label;
  ASSERT_FALSE(hosq::detail::parse_value<msgpack::Reader<>>(payload, valid));
  EXPECT_EQ(*payload.values, (std::vector<int>{1, 2, 3}));
  const auto too_large = prefix + msgpack_octets({0xdd, 0xff, 0xff, 0xff, 0xff});
  Payload truncated_payload;
  EXPECT_EQ(hosq::detail::parse_value<msgpack::Reader<>>(truncated_payload, too_large).code,
            EC::unexpected_eof);
}

template <class Value>
auto read_msgpack_semantic(std::string_view input, Value& value) -> Error {
  msgpack::Reader<> reader;
  msgpack::Reader<>::state_type state;
  reader.reset(state, input);
  if (!reader.next_token(state) || !reader.read_semantic(state, value) || !reader.next_token(state))
    return reader.error(state);
  return reader.error(state);
}

auto extension_payload(std::int8_t tag, std::string_view bytes) -> ExtensionValue {
  ExtensionValue result{.type = tag, .payload = {}};
  for (unsigned char byte : bytes) result.payload.push_back(static_cast<std::byte>(byte));
  return result;
}

TEST(MessagePackSemantic, TimestampChoosesSmallestExactWireFormat) {
  struct Case {
    InstantValue value;
    std::string wire;
  };

  const std::vector<Case> cases{
      {.value = {.seconds = 0, .nanoseconds = 0}, .wire = msgpack_octets({0xd6, 0xff, 0, 0, 0, 0})},
      {.value = {.seconds = 0xffffffffLL, .nanoseconds = 0},
       .wire = msgpack_octets({0xd6, 0xff, 0xff, 0xff, 0xff, 0xff})},
      {.value = {.seconds = 0x100000000LL, .nanoseconds = 0},
       .wire = msgpack_octets({0xd7, 0xff, 0, 0, 0, 1, 0, 0, 0, 0})},
      {.value = {.seconds = 0, .nanoseconds = 1},
       .wire = msgpack_octets({0xd7, 0xff, 0, 0, 0, 4, 0, 0, 0, 0})},
      {.value = {.seconds = 0x3ffffffffLL, .nanoseconds = 999999999},
       .wire = msgpack_octets({0xd7, 0xff, 0xee, 0x6b, 0x27, 0xff, 0xff, 0xff, 0xff, 0xff})},
      {.value = {.seconds = 0x400000000LL, .nanoseconds = 0},
       .wire = msgpack_octets({0xc7, 12, 0xff, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0})},
      {.value = {.seconds = -1, .nanoseconds = 999999999},
       .wire = msgpack_octets({0xc7, 12, 0xff, 0x3b, 0x9a, 0xc9, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                               0xff, 0xff, 0xff})},
      {.value = {.seconds = std::numeric_limits<std::int64_t>::min(), .nanoseconds = 0},
       .wire = msgpack_octets({0xc7, 12, 0xff, 0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0})},
      {.value = {.seconds = std::numeric_limits<std::int64_t>::max(), .nanoseconds = 999999999},
       .wire = msgpack_octets({0xc7, 12, 0xff, 0x3b, 0x9a, 0xc9, 0xff, 0x7f, 0xff, 0xff, 0xff, 0xff,
                               0xff, 0xff, 0xff})},
  };
  for (const auto& test : cases) {
    std::string output;
    msgpack::Writer<> writer(output);
    ASSERT_TRUE(writer.write_semantic(test.value));
    EXPECT_EQ(output, test.wire);
    InstantValue decoded;
    ASSERT_TRUE(read_msgpack_semantic(test.wire, decoded).is_ok());
    EXPECT_EQ(decoded, test.value);
    ExtensionValue opaque;
    ASSERT_TRUE(read_msgpack_semantic(test.wire, opaque).is_ok());
    EXPECT_EQ(opaque.type, -1);
    std::string preserved;
    msgpack::Writer<> opaque_writer(preserved);
    ASSERT_TRUE(opaque_writer.write_semantic(opaque));
    EXPECT_EQ(preserved, test.wire);
  }
}

TEST(MessagePackSemantic, TimestampRoundTripsAllBoundarySubseconds) {
  for (auto seconds : std::array<std::int64_t, 10>{
           std::numeric_limits<std::int64_t>::min(), -2, -1, 0, 1, 0xffffffffLL, 0x100000000LL,
           0x3ffffffffLL, 0x400000000LL, std::numeric_limits<std::int64_t>::max()}) {
    for (auto nanos : {0U, 1U, 999999999U}) {
      const InstantValue original{.seconds = seconds, .nanoseconds = nanos};
      std::string wire;
      msgpack::Writer<> writer(wire);
      ASSERT_TRUE(writer.write_semantic(original));
      InstantValue decoded;
      ASSERT_TRUE(read_msgpack_semantic(wire, decoded).is_ok());
      EXPECT_EQ(decoded, original);
    }
  }
}

TEST(MessagePackSemantic, TimestampRejectsInvalidTagLengthAndNanoseconds) {
  const auto nanos64 = msgpack_octets({0xd7, 0xff, 0xee, 0x6b, 0x28, 0, 0, 0, 0, 0});
  const auto nanos96 = msgpack_octets({0xc7, 12, 0xff, 0x3b, 0x9a, 0xca, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  for (const auto& wire : {nanos64, nanos96}) {
    InstantValue instant{.seconds = 123, .nanoseconds = 456};
    ExtensionValue opaque;
    EXPECT_EQ(read_msgpack_semantic(wire, instant).code, EC::out_of_range);
    EXPECT_EQ(instant, InstantValue{});
    EXPECT_EQ(read_msgpack_semantic(wire, opaque).code, EC::out_of_range);
  }
  for (auto size : {0, 1, 2, 3, 5, 7, 9, 11, 13, 16}) {
    const auto wire =
        msgpack_octets({0xc7, static_cast<unsigned>(size), 0xff}) + std::string(size, '\0');
    InstantValue instant;
    ExtensionValue opaque;
    EXPECT_EQ(read_msgpack_semantic(wire, instant).code, EC::invalid_length);
    EXPECT_EQ(read_msgpack_semantic(wire, opaque).code, EC::invalid_length);
  }
  InstantValue instant;
  EXPECT_EQ(read_msgpack_semantic(msgpack_octets({0xd6, 0xfe, 0, 0, 0, 0}), instant).code,
            EC::type_mismatch);
  EXPECT_EQ(read_msgpack_semantic(msgpack_octets({42}), instant).code, EC::type_mismatch);
}

TEST(MessagePackSemantic, TimestampAndExtensionRejectEveryTruncation) {
  for (const auto& wire : {msgpack_octets({0xd6, 0xff, 0, 0, 0, 0}),
                           msgpack_octets({0xd7, 0xff, 0, 0, 0, 4, 0, 0, 0, 0}),
                           msgpack_octets({0xc7, 12, 0xff, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff,
                                           0xff, 0xff, 0xff})}) {
    for (std::size_t length = 0; length < wire.size(); ++length) {
      InstantValue instant;
      ExtensionValue opaque;
      const auto truncated = std::string_view(wire).substr(0, length);
      EXPECT_EQ(read_msgpack_semantic(truncated, instant).code, EC::unexpected_eof);
      EXPECT_EQ(read_msgpack_semantic(truncated, opaque).code, EC::unexpected_eof);
    }
  }
}

TEST(MessagePackSemantic, InvalidTypedTimestampWritesNoBytes) {
  for (auto nanos : {1000000000U, 1073741823U, 0xffffffffU}) {
    std::string output;
    msgpack::Writer<> writer(output);
    EXPECT_FALSE(writer.write_semantic(InstantValue{0, nanos}));
    EXPECT_EQ(writer.error().code, EC::out_of_range);
    EXPECT_TRUE(output.empty());
  }
  for (const auto& wire : {std::string(3, '\0'), msgpack_octets({0xee, 0x6b, 0x28, 0, 0, 0, 0, 0}),
                           msgpack_octets({0x3b, 0x9a, 0xca, 0, 0, 0, 0, 0, 0, 0, 0, 0})}) {
    std::string output;
    msgpack::Writer<> writer(output);
    EXPECT_FALSE(writer.write_semantic(extension_payload(-1, wire)));
    EXPECT_TRUE(output.empty());
  }
}

TEST(MessagePackSemantic, OpaqueExtensionPreservesSignedTagsAndPayloads) {
  for (auto length : {0U, 1U, 2U, 3U, 4U, 8U, 16U, 17U, 255U, 256U, 65535U, 65536U}) {
    std::string payload(length, '\0');
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<char>(i);
    for (auto tag : std::array<std::int8_t, 4>{-128, -2, 0, 127}) {
      const auto original = extension_payload(tag, payload);
      std::string wire;
      msgpack::Writer<> writer(wire);
      ASSERT_TRUE(writer.write_semantic(original));
      ExtensionValue decoded;
      ASSERT_TRUE(read_msgpack_semantic(wire, decoded).is_ok());
      EXPECT_EQ(decoded, original);
      std::string second;
      msgpack::Writer<> second_writer(second);
      ASSERT_TRUE(second_writer.write_semantic(decoded));
      EXPECT_EQ(second, wire);
      const unsigned marker = static_cast<unsigned char>(wire.front());
      if (length == 1 || length == 2 || length == 4 || length == 8 || length == 16)
        EXPECT_GE(marker, 0xd4U);
      else
        EXPECT_EQ(marker, length <= 255 ? 0xc7U : length <= 65535 ? 0xc8U : 0xc9U);
    }
  }
}

TEST(MessagePackSemantic, OpaqueTimestampPreservesValidNonminimalPayload) {
  const auto payload = msgpack_octets({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1});
  const auto wire = msgpack_octets({0xc7, 12, 0xff}) + payload;
  ExtensionValue opaque;
  ASSERT_TRUE(read_msgpack_semantic(wire, opaque).is_ok());
  std::string output;
  msgpack::Writer<> writer(output);
  ASSERT_TRUE(writer.write_semantic(opaque));
  EXPECT_EQ(output, wire);
  InstantValue instant;
  ASSERT_TRUE(read_msgpack_semantic(wire, instant).is_ok());
  EXPECT_EQ(instant, (InstantValue{1, 0}));
}

TEST(MessagePackSemantic, TypedWritesRespectWriterRootAndOutputLimits) {
  std::string output;
  msgpack::Writer<> writer(output);
  ASSERT_TRUE(writer.write_semantic(InstantValue{0, 0}));
  const auto first = output;
  EXPECT_FALSE(writer.write_semantic(extension_payload(0, "x")));
  EXPECT_EQ(writer.error().code, EC::invalid_state);
  EXPECT_EQ(output, first);

  std::string limited;
  msgpack::Writer<64, 5> small(limited);
  EXPECT_FALSE(small.write_semantic(InstantValue{0, 0}));
  EXPECT_EQ(small.error().code, EC::output_too_large);

  InstantValue value;
  EXPECT_EQ(read_msgpack_semantic(first + msgpack_octets({0}), value).code, EC::trailing_data);
}

TEST(MessagePackSemantic, PublicAliasesUseSemanticCodecs) {
  const auto timestamp = msgpack_octets({0xd7, 0xff, 0xee, 0x6b, 0x27, 0xfc, 0, 0, 0, 42});
  types::Instant instant;
  ASSERT_TRUE(hosq::detail::decode_into<msgpack::Reader<>>(instant, timestamp).is_ok());
  EXPECT_EQ(instant.value(), (InstantValue{42, 999999999}));
  std::string timestamp_copy;
  ASSERT_FALSE(hosq::dump<msgpack::Writer<>>(instant, timestamp_copy));
  EXPECT_EQ(timestamp_copy, timestamp);

  const auto opaque_wire = msgpack_octets({0xd6, 0x80, 0, 0xff, 0xc1, 42});
  types::Extension extension;
  ASSERT_TRUE(hosq::detail::decode_into<msgpack::Reader<>>(extension, opaque_wire).is_ok());
  EXPECT_EQ(extension.value(), extension_payload(-128, msgpack_octets({0, 0xff, 0xc1, 42})));
  std::string opaque_copy;
  ASSERT_FALSE(hosq::dump<msgpack::Writer<>>(extension, opaque_copy));
  EXPECT_EQ(opaque_copy, opaque_wire);

  EXPECT_EQ(hosq::detail::decode_into<msgpack::Reader<>>(instant, opaque_wire).code,
            EC::type_mismatch);
  EXPECT_EQ(
      hosq::detail::decode_into<msgpack::Reader<>>(extension, msgpack_octets({0xc4, 1, 0})).code,
      EC::type_mismatch);
  types::Bytes bytes;
  EXPECT_EQ(hosq::detail::decode_into<msgpack::Reader<>>(bytes, opaque_wire).code,
            EC::type_mismatch);
}

TEST(MessagePackSemantic, ForgedExtensionTokensRejectInvalidPayloadBounds) {
  const std::string input = msgpack_octets({0xff, 0, 0, 0, 0});

  struct Case {
    std::string_view input;
    std::size_t offset;
    std::size_t length;
  };

  for (const auto& test : std::array<Case, 6>{{
           {.input = input, .offset = input.size() + 1, .length = 1},
           {.input = input, .offset = 0, .length = 0},
           {.input = input, .offset = input.size(), .length = 1},
           {.input = input, .offset = 1, .length = input.size()},
           {.input = input, .offset = 1, .length = std::numeric_limits<std::size_t>::max()},
           {.input = {}, .offset = 0, .length = 1},
       }}) {
    msgpack::Reader<> reader;
    msgpack::Reader<>::state_type state;
    auto prepare_state = [&]() -> auto {
      reader.reset(state, test.input);
      state.token = {.offset = test.offset,
                     .length = test.length,
                     .type = TokenType::Scalar,
                     .context = static_cast<std::uint8_t>(detail::NativeContext::extension)};
    };
    prepare_state();
    InstantValue instant{.seconds = 123, .nanoseconds = 456};
    EXPECT_FALSE(reader.read_semantic(state, instant));
    EXPECT_EQ(reader.error(state).code, EC::invalid_length);
    EXPECT_EQ(instant, InstantValue{});

    prepare_state();
    auto extension = extension_payload(5, "payload");
    EXPECT_FALSE(reader.read_semantic(state, extension));
    EXPECT_EQ(reader.error(state).code, EC::invalid_length);
    EXPECT_EQ(extension, ExtensionValue{});
  }
}

TEST(MsgpackSemantic, ShortStringsUseSameBytesAcrossStagingAndOutputLimits) {
  const std::string short_value = std::string(30, 'x') + '\0';
  const auto suffix = msgpack_octets({0xbf}) + short_value;
  std::string out;
  msgpack::Writer writer(out);
  ASSERT_TRUE(writer.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(writer.write_string(""));
  ASSERT_TRUE(writer.write_string(short_value));
  ASSERT_TRUE(writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(writer.write({0, TokenType::End, 0}).empty());
  EXPECT_EQ(out, msgpack_octets({0x92, 0xa0}) + suffix);

  // The binary value takes 4094 bytes so the following string spans staging.
  const std::string binary(4091, 'x');
  const BytesView binary_view{::hosq::detail::byte_data(binary.data()), binary.size()};
  std::string crossing;
  msgpack::Writer crossing_writer(crossing);
  ASSERT_TRUE(crossing_writer.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(crossing_writer.write_binary(binary_view));
  ASSERT_TRUE(crossing_writer.write_string(short_value));
  ASSERT_TRUE(crossing_writer.write({0, TokenType::ArrayEnd, 0}).empty());
  ASSERT_TRUE(crossing_writer.write({0, TokenType::End, 0}).empty());
  EXPECT_EQ(crossing, msgpack_octets({0x92, 0xc5, 0x0f, 0xfb}) + binary + suffix);

  std::string partial;
  msgpack::Writer<64, 4096> limited(partial);
  ASSERT_TRUE(limited.write({0, TokenType::ArrayBegin, 0}).empty());
  ASSERT_TRUE(limited.write_binary(binary_view));
  EXPECT_FALSE(limited.write_string(short_value));
  EXPECT_EQ(limited.error().code, EC::output_too_large);
  EXPECT_EQ(partial, msgpack_octets({0x90, 0xc5, 0x0f, 0xfb}) + binary);
}

TEST(MsgpackSemantic, IntegerMarkersUseTheSmallestExactWidth) {
  // Scalar and DOM writers share the encoder, so compare both to wire bytes.
  const auto check = []<class T>(T value, std::initializer_list<unsigned> octets) -> void {
    const auto expected = msgpack_octets(octets);
    std::string scalar;
    msgpack::Writer writer(scalar);
    ASSERT_TRUE(writer.write_number(value));
    EXPECT_EQ(scalar, expected) << value;
    auto doc = Dom::null();
    ASSERT_TRUE(doc.root().try_set(value));
    std::string encoded;
    ASSERT_FALSE(dump<msgpack::Writer<>>(doc, encoded));
    EXPECT_EQ(encoded, expected) << value;
  };
  check(INT64_MIN, {0xd3, 0x80, 0, 0, 0, 0, 0, 0, 0});
  check(-2147483649LL, {0xd3, 0xff, 0xff, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff});
  check(-2147483648LL, {0xd2, 0x80, 0, 0, 0});
  check(-32769LL, {0xd2, 0xff, 0xff, 0x7f, 0xff});
  check(-32768LL, {0xd1, 0x80, 0});
  check(-129LL, {0xd1, 0xff, 0x7f});
  check(-128LL, {0xd0, 0x80});
  check(-33LL, {0xd0, 0xdf});
  check(-32LL, {0xe0});
  check(127LL, {0x7f});
  check(128LL, {0xcc, 0x80});
  check(255ULL, {0xcc, 0xff});
  check(256ULL, {0xcd, 1, 0});
  check(65535ULL, {0xcd, 0xff, 0xff});
  check(65536ULL, {0xce, 0, 1, 0, 0});
  check(4294967295LL, {0xce, 0xff, 0xff, 0xff, 0xff});
  check(4294967296LL, {0xcf, 0, 0, 0, 1, 0, 0, 0, 0});
  check(UINT64_MAX, {0xcf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff});
}

TEST(MsgpackSemantic, BulkIntegersMatchScalarAcrossWidthAndStagingBoundaries) {
  const auto check = []<class T>(std::initializer_list<T> edges) -> auto {
    for (std::size_t n : std::array<std::size_t, 8>{0, 1, 15, 16, 454, 455, 456, 1024}) {
      std::vector<T> values;
      for (std::size_t i = 0; i < n; ++i) values.push_back(edges.begin()[i % edges.size()]);
      std::string direct, scalar;
      msgpack::Writer a(direct), b(scalar);
      ASSERT_TRUE(a.write_number_array(std::span<const T>(values)));
      ASSERT_TRUE(b.write({0, TokenType::ArrayBegin, 0}).empty());
      for (auto v : values) ASSERT_TRUE(b.write_number(v));
      ASSERT_TRUE(b.write({0, TokenType::ArrayEnd, 0}).empty());
      EXPECT_EQ(direct, scalar);
    }
  };
  check.operator()<std::int64_t>({INT64_MIN, INT32_MIN, INT16_MIN, -129, -33, -32, -1, 0, 127, 128,
                                  255, 256, 65536, INT64_MAX});
  check.operator()<std::uint64_t>({0, 127, 128, 255, 256, 65535, 65536, UINT32_MAX, UINT64_MAX});
}

TEST(MsgpackSemantic, IntegerAcrossStagingAndOutputLimits) {
  // The final 9-byte integer starts at 4093.
  std::vector<std::int64_t> values(4091);
  values.back() = std::numeric_limits<std::int64_t>::min();
  std::string prefix = msgpack_octets({0xdc, 0x0f, 0xfb});
  prefix.append(4090, '\0');
  const auto expected = prefix + msgpack_octets({0xd3, 0x80}) + std::string(7, '\0');

  std::string out;
  msgpack::Writer writer(out);
  ASSERT_TRUE(writer.write_number_array(std::span<const std::int64_t>(values)));
  EXPECT_EQ(out, expected);

  std::string partial;
  msgpack::Writer<64, 4096> limited(partial);
  EXPECT_FALSE(limited.write_number_array(std::span<const std::int64_t>(values)));
  EXPECT_EQ(limited.error().code, EC::output_too_large);
  EXPECT_EQ(partial, prefix);
}

}  // namespace
