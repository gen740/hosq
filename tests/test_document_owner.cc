#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "hosq/format/cli/reader.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/json/writer.hh"
#include "hosq/hosq.hh"

namespace {
namespace t = hosq::types;
using R = hosq::json::Reader<>;
using Fixed = hosq::json::ZeroAllocReader<8>;

struct User {
  hosq::Field<"name", t::String> name;
  hosq::Field<"id", t::Int32> id;
};

static_assert(!std::copyable<hosq::Document<User>>);
static_assert(std::movable<hosq::Document<User>>);
static_assert(!std::movable<hosq::Document<hosq::StaticDom<5>>>);
static_assert(std::same_as<t::Dom::storage_type, hosq::Dom>);
template <class T>
concept DirectParse = requires(T& t) { hosq::parse<R>(t, "{}"); };
static_assert(!DirectParse<User> && !DirectParse<hosq::Dom>);

template <class T>
concept AcceptsWriterInstance =
    requires(const T& value, hosq::json::Writer<>& writer) { hosq::dump(value, writer); };

static_assert(!AcceptsWriterInstance<User>);
static_assert(!AcceptsWriterInstance<hosq::Dom>);
static_assert(!AcceptsWriterInstance<hosq::DomView>);
static_assert(!AcceptsWriterInstance<hosq::Document<User>>);
static_assert(!AcceptsWriterInstance<hosq::Document<>>);
static_assert(!AcceptsWriterInstance<hosq::Document<hosq::StaticDom<5>>>);

TEST(DocumentOwner, DumpCurrentResult) {
  using W = hosq::json::Writer<>;
  auto verify = []<class Reader, class T>(hosq::Document<T>& doc) -> void {
    constexpr std::string_view input = R"({"name":"Ada","id":42})";
    std::string output;
    doc.assign(input);
    EXPECT_EQ(hosq::dump<W>(doc, output).code, hosq::ErrorCode::invalid_state);
    ASSERT_FALSE(hosq::parse<Reader>(doc));
    const auto& result = doc;
    ASSERT_FALSE(hosq::dump<W>(result, output));
    EXPECT_EQ(output, input);
    doc.assign("[");
    std::string second;
    ASSERT_FALSE(hosq::dump<W>(result, second));
    EXPECT_EQ(second, input);
    ASSERT_TRUE(hosq::parse<Reader>(doc));
    EXPECT_EQ(hosq::dump<W>(doc, output).code, hosq::ErrorCode::invalid_state);
    doc.reset();
    EXPECT_EQ(hosq::dump<W>(doc, output).code, hosq::ErrorCode::invalid_state);
  };
  hosq::Document<User> typed;
  hosq::Document<> dynamic;
  hosq::Document<hosq::StaticDom<5>> fixed;
  verify.template operator()<R>(typed);
  verify.template operator()<R>(dynamic);
  verify.template operator()<Fixed>(fixed);
}

TEST(DocumentOwner, MutableValuesAndDomProjection) {
  hosq::Document<> dom;
  dom.assign(R"({"name":"a\nb","id":23})");
  ASSERT_FALSE(hosq::parse<R>(dom));
  (*dom)["id"] = 42;
  hosq::Document<User> user;
  user.assign(dom->view());
  dom.reset();
  ASSERT_FALSE(hosq::parse<hosq::DomReader>(user));
  EXPECT_EQ(*user->name, "a\nb");
  EXPECT_EQ(*user->id, 42);
  *user->id = 13;
  auto other = std::move(user);
  EXPECT_EQ(*other->id, 13);
  EXPECT_EQ(*other->name, "a\nb");
  other.assign("{}");
  EXPECT_TRUE(hosq::parse<R>(other));
  EXPECT_FALSE(other);
}

TEST(DocumentOwner, WrongReaderConsumesOnlyThePendingInputAndAllowsReuse) {
  constexpr auto input = R"({"name":"Alice","id":7})";
  hosq::Document<> dom;
  dom.assign(input);
  ASSERT_FALSE(hosq::parse<R>(dom));

  hosq::Document<User> user;
  user.assign(input);
  EXPECT_EQ(hosq::parse<hosq::DomReader>(user).code, hosq::ErrorCode::invalid_state);
  EXPECT_FALSE(user);
  EXPECT_EQ(hosq::parse<R>(user).code, hosq::ErrorCode::invalid_state);

  user.assign(dom.view());
  EXPECT_EQ(hosq::parse<R>(user).code, hosq::ErrorCode::invalid_state);
  EXPECT_FALSE(user);
  EXPECT_EQ(hosq::parse<hosq::DomReader>(user).code, hosq::ErrorCode::invalid_state);

  user.assign(dom.view());
  ASSERT_FALSE(hosq::parse<hosq::DomReader>(user));
  EXPECT_EQ(*user->name, "Alice");
  user.assign(std::string(input));
  ASSERT_FALSE(hosq::parse<R>(user));
  EXPECT_EQ(*user->id, 7);
}

TEST(DocumentOwner, CliUsesTheSameEntry) {
  hosq::Document<User> d;
  const std::array args = {"tool", "--id", "17", "--name", "two words"};
  d.assign(hosq::cli::from_argv(5, args.data()));
  ASSERT_FALSE(hosq::parse<hosq::cli::Reader>(d));
  EXPECT_EQ(*d->name, "two words");
  EXPECT_EQ(*d->id, 17);
}

TEST(DocumentOwner, BorrowResetAndReplacement) {
  hosq::Document<> d;
  std::string text = R"({"x":"a\nb"})";
  text.resize(text.size() + hosq::Document<>::padding_bytes);
  d.borrow(text, text.size() - hosq::Document<>::padding_bytes);
  ASSERT_FALSE(hosq::parse<R>(d));
  EXPECT_EQ(d->view()["x"], "a\nb");
  auto cap = d->node_capacity();
  d.reset();
  EXPECT_FALSE(d);
  d.assign("[]");
  ASSERT_FALSE(hosq::parse<R>(d));
  EXPECT_GE(d->node_capacity(), cap);
  d.borrow({}, 1);
  EXPECT_EQ(hosq::parse<R>(d).code, hosq::ErrorCode::invalid_state);
  EXPECT_FALSE(d);
  d.borrow(text, text.size() - hosq::Document<>::padding_bytes);
  d.assign("false");
  ASSERT_FALSE(hosq::parse<R>(d));
  EXPECT_EQ(d->view(), false);
}

template <class T>
concept TemporaryView = requires { T{}.view(); };

static_assert(!TemporaryView<hosq::Document<>>);
static_assert(!TemporaryView<hosq::Document<hosq::StaticDom<3>>>);
static_assert(!std::constructible_from<hosq::Document<User>, std::size_t>);

TEST(DocumentOwner, StableDomViewsAndReservation) {
  hosq::Document<> destination;
  EXPECT_TRUE(destination.view().empty());
  hosq::DomView old;
  {
    hosq::Document<> doc(128);
    EXPECT_FALSE(doc);
    EXPECT_TRUE(doc.view().empty());
    doc.assign(R"({"key":"a\nb"})");
    ASSERT_FALSE(hosq::parse<R>(doc));
    EXPECT_GE(doc->node_capacity(), 128u);
    old = doc.view();
    doc.assign("[42]");
    auto middle = std::move(doc);
    // A moved-from document must report an empty view.
    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_TRUE(doc.view().empty());
    destination = std::move(middle);
  }
  EXPECT_EQ(old["key"], "a\nb");
  EXPECT_EQ(destination.view()["key"], "a\nb");
  ASSERT_FALSE(hosq::parse<R>(destination));
  EXPECT_EQ(destination.view()[0], 42);
  destination.reset();
  EXPECT_TRUE(destination.view().empty());
  destination.assign("[");
  EXPECT_TRUE(hosq::parse<R>(destination));
  EXPECT_TRUE(destination.view().empty());
}

TEST(DocumentOwner, StaticUsesNoDynamicFallback) {
  hosq::Document<hosq::StaticDom<3>> d{};
  EXPECT_TRUE(d.view().empty());
  std::string ok = "[1,2]", over = "[1,2,3]";
  ok.resize(ok.size() + hosq::Document<>::padding_bytes);
  d.borrow(ok, ok.size() - hosq::Document<>::padding_bytes);
  ASSERT_FALSE(hosq::parse<Fixed>(d));
  EXPECT_EQ(d.view()[1], 2);
  over.resize(over.size() + hosq::Document<>::padding_bytes);
  d.borrow(over, over.size() - hosq::Document<>::padding_bytes);
  EXPECT_EQ(hosq::parse<Fixed>(d).code, hosq::ErrorCode::output_too_large);
  EXPECT_FALSE(d);
}

TEST(DocumentOwner, EmbeddedDom) {
  struct Wrapped {
    hosq::Field<"part", t::Dom> part;
  };

  hosq::Document<Wrapped> d;
  d.assign(R"({"part":{"id":7}})");
  ASSERT_FALSE(hosq::parse<R>(d));
  EXPECT_EQ(d->part->view()["id"], 7);
}

TEST(DocumentOwner, SmallDomGrowthAndReuse) {
  hosq::Document<> doc;
  doc.assign(R"({"name":"a\nb","items":[1,2]})");
  ASSERT_FALSE(hosq::parse<R>(doc));
  auto view = doc.view();
  auto moved = std::move(doc);
  EXPECT_EQ(view["name"], "a\nb");
  auto capacity = moved->node_capacity();
  ASSERT_GT(capacity, 0u);
  for (std::size_t i = 0; i < capacity; ++i) (*moved)["items"].push_back(3);
  EXPECT_GT(moved->node_capacity(), capacity);
  EXPECT_EQ(moved.view()["items"].size(), capacity + 2);
  EXPECT_EQ(moved.view()["name"], "a\nb");
  auto grown = moved->node_capacity();
  moved.reset();
  moved.assign("[true]");
  ASSERT_FALSE(hosq::parse<R>(moved));
  EXPECT_EQ(moved.view()[0], true);
  EXPECT_GE(moved->node_capacity(), grown);
}

TEST(DocumentOwner, SmallDomMovedOutAndReplaced) {
  hosq::Dom detached;
  {
    hosq::Document<> doc;
    doc.assign("[1,2]");
    ASSERT_FALSE(hosq::parse<R>(doc));
    detached = std::move(*doc);
    doc.assign("[3]");
    ASSERT_FALSE(hosq::parse<R>(doc));
    EXPECT_EQ(doc.view()[0], 3);
  }
  EXPECT_EQ(detached.view()[0], 1);
  detached.push_back(4);
  EXPECT_EQ(detached.view()[2], 4);

  hosq::Document<> doc;
  doc.assign(R"({"name":"a\nb"})");
  ASSERT_FALSE(hosq::parse<R>(doc));
  doc->compact();
  detached = std::move(*doc);
  doc = {};
  EXPECT_EQ(detached.view()["name"], "a\nb");
}

TEST(DocumentOwner, SmallStagingAndLiveViews) {
  hosq::Document<User> first;
  for (const auto n : {255u, 256u, 257u, 21u}) {
    std::string text = R"({"name":"abc","id":7})";
    text.resize(n, ' ');
    first.reset();
    first.assign(std::string_view(text));
    text.assign(n, 'x');
    auto moved = std::move(first);
    ASSERT_FALSE(hosq::parse<R>(moved));
    const auto old = *moved->name;
    moved.assign(R"({"name":"new","id":8})");
    EXPECT_EQ(old, "abc");
    first = std::move(moved);
    EXPECT_EQ(old, "abc");
    ASSERT_FALSE(hosq::parse<R>(first));
    EXPECT_EQ(*first->name, "new");
  }
}

TEST(DocumentOwner, SmallStagingReplacementAndFailure) {
  hosq::Document<> d;
  d.assign("[]");
  d.assign(std::string_view{});
  EXPECT_TRUE(hosq::parse<R>(d));
  d.assign("[1]");
  d.assign(std::string("[2]"));
  ASSERT_FALSE(hosq::parse<R>(d));
  EXPECT_EQ(d.view()[0], 2);
  d.reset();
  d.assign("bad");
  std::string wire = "[3]";
  wire.resize(wire.size() + hosq::Document<>::padding_bytes);
  d.borrow(wire, wire.size() - hosq::Document<>::padding_bytes);
  ASSERT_FALSE(hosq::parse<R>(d));
  EXPECT_EQ(d.view()[0], 3);
}

TEST(DocumentOwner, BorrowRequiresWritableSuffix) {
  auto verify = []<class Reader, class Doc>(Doc& doc) -> void {
    constexpr auto padding = Doc::padding_bytes;
    std::array<char, 3 + padding + 1> bytes{'[', '1', ']'};
    auto storage = std::span<char>(bytes);
    for (auto size : {std::size_t{5}, bytes.size() + 1, std::numeric_limits<std::size_t>::max()}) {
      doc.assign("false");
      doc.borrow(storage, size);
      EXPECT_EQ(hosq::parse<Reader>(doc).code, hosq::ErrorCode::invalid_state);
    }
    bytes[3] = 'x';
    bytes.back() = '!';
    doc.borrow(storage, 3);
    ASSERT_FALSE(hosq::parse<Reader>(doc));
    EXPECT_EQ(doc.view()[0], 1);
    doc.reset();
    EXPECT_EQ(bytes[3], 0);
    EXPECT_EQ(bytes.back(), '!');
    doc.borrow(storage.first(padding), 0);
    EXPECT_EQ(hosq::parse<Reader>(doc).code, hosq::ErrorCode::unexpected_eof);
  };
  hosq::Document<> dynamic;
  hosq::Document<hosq::StaticDom<2>> fixed;
  verify.template operator()<R>(dynamic);
  verify.template operator()<hosq::json::ZeroAllocReader<4>>(fixed);
}

}  // namespace
