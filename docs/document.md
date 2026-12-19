# Reading into a Document

Choose the result type when you create the document. Choose the wire format
when you parse. Keep the document alive while using its views.

| You need | Document | Input |
| --- | --- | --- |
| Known fields | `hosq::Document<User>` | `read` or `assign` |
| A mutable tree | `hosq::Document<>` | `read` or `assign` |
| In-place JSON | `hosq::Document<>` | `borrow` a writable buffer |
| Fixed JSON storage | `hosq::Document<hosq::StaticDom<N>>` | `borrow` with `json::ZeroAllocReader<Depth>` |

## Read a typed document

```cpp
#include <hosq/document.hh>
#include <hosq/format/json/reader.hh>

struct User {
  hosq::Field<"name", hosq::types::String> name;
};

int main() {
  hosq::Document<User> doc;
  if (auto io = doc.read("user.json")) return 1;
  if (auto error = hosq::parse<hosq::json::Reader<>>(doc)) return 2;
  return doc->name->empty() ? 3 : 0;
}
```

## Read a DOM

`hosq::Document<>` is shorthand for `hosq::Document<hosq::Dom>`. The reader
stays the same when you switch from a schema to a tree.

```cpp
hosq::Document<> tree;
tree.assign(std::string_view{R"({"user":{"name":"Ada"}})"});
if (auto error = hosq::parse<hosq::json::Reader<>>(tree)) return 1;
auto root = tree.view();
```

Use `hosq::Document<> doc(128);` to reserve space for 128 nodes, counting object
keys and containers. The reservation can grow. `doc.view()` returns an empty
view before parsing or after reset. Views of a published DOM stay valid when
ownership moves to another document. Typed text and array fields expose views into document storage.

## Field storage and lifetime

| Schema | Field storage | Lifetime |
| --- | --- | --- |
| `types::String` | `std::string_view` | Decoded UTF-8 in the document |
| `types::Array<E>` | `std::span<const E::storage_type>` | Contiguous elements in the document |
| `types::Dom` | Mutable DOM field | Independent subtree |

Move the document to transfer its views and backing storage together.
Copying a view leaves its lifetime unchanged. Copy the text or elements you
need before resetting the document. A shallow copy of an array of records
can still contain views into the original document.

For built-in JSON schemas, a `types::String` view can point into the
document's own input even when the JSON contains escapes. The direct
reader validates the document before decoding those strings in place.
Passing a `std::string_view` to `assign` leaves the caller's bytes untouched.

A typed document keeps input bytes, record arrays and decoded text alive
for its views. The arena can grow in blocks without moving earlier arrays.
The YAML reader can reuse blocks for its event tape and retain a separate
text buffer for escaped and folded strings. These buffers can stay allocated
after a read, even if the visible result is small.

A copied `hosq::Dom` is independent. Moving out a DOM
can preserve references to the wire. Compact the DOM before moving it out
if its backing bytes will disappear.

## Ownership and reuse

| After this operation | Pending input | Previous result and views |
| --- | --- | --- |
| `assign` or successful `read` | Ready | Still valid |
| Failed file or stream read | None | Still valid |
| Successful `parse` | Consumed | Replaced by the new result |
| Failed `parse` or `reset` | None | Discarded |

An ordinary document has a single owner. Moving the document transfers its
state without relocating decoded views. If multiple owners are needed, use
`std::shared_ptr<hosq::Document<T>>` and synchronize access, including lazy
string reads. The result is mutable. A manually assigned string view or span
still depends on its own backing storage.

* `assign(std::string_view)` copies bytes. Passing an rvalue string permits
  storage transfer. `read(path)` and `read(stream)` prepare bytes with the same
  64-byte zero padding, excluded from the logical input length.
* `if (doc)` tests for a result. Parsing without new input returns `invalid_state`.
* On a fresh dynamic document, `assign(view)` can allocate the input copy
  and document state together. Small DOMs can fit their initial nodes in
  the same allocation. Larger trees grow a separate node buffer.
* For repeated reads, finish using the current views and call `reset()`
  before the next `assign`. This releases any borrow and lets the document
  reuse input and node capacity. A typed document destroys the old values
  and rewinds its arena. Larger inputs, a different allocation order and
  owning fields may still allocate.
  Assigning while a result is live can require another input buffer.
  Destroy the document to release its retained capacity.
* A required field such as
  `Field<"labels", t::Mapping<t::String, t::String>>` in a standard-layout
  root object can reuse its entry vector across reads. The keys and values
  are views. They expire on reset even when the entry storage is reused.
  Moving the vector out transfers its capacity to the caller.
* When writing a dynamic document in the same format, HOSQ can use the
  input length to reserve space in an empty output string. Edits can make
  the output larger. Call `output.clear()` before the next write to reuse
  its capacity.
* For YAML, the default reader can build a `Document<>` directly in the
  node buffer. It decodes simple escapes in place after validating the
  document. Folded text can reuse the DOM byte arena. Tags, aliases and
  duplicate-key checks use an intermediate event stream and may allocate
  even after `reset()`.

## Move a string

For `Document<User>` or `Document<>`, call
`input.reserve(payload_size + Doc::padding_bytes)` before filling the string,
where `Doc` is your document type. Keep `input.size()` equal to the payload
length. Then `doc.assign(std::move(input))` can append the padding without
growing the buffer. Calling `reserve` after filling it can itself reallocate.
See the [worked example](document.html#move-input).

## Reuse a document and output string

Keep both objects outside the loop. Finish using the current views before
calling `reset()` and consume the output before the next `clear()`.

```cpp
#include <array>
#include <iostream>
#include <string>
#include <string_view>

#include <hosq/document.hh>
#include <hosq/format/json/reader.hh>
#include <hosq/format/json/writer.hh>

namespace t = hosq::types;

struct Menu {
  hosq::Field<"labels", t::Mapping<t::String, t::String>> labels;
};

int main() {
  constexpr std::array<std::string_view, 2> inputs{
      R"({"labels":{"save":"Save"}})", R"({"labels":{"save":"Enregistrer"}})"};
  hosq::Document<Menu> doc;
  std::string output;
  for (auto input : inputs) {
    doc.reset();
    doc.assign(input);
    if (hosq::parse<hosq::json::Reader<>>(doc)) return 1;
    output.clear();
    if (hosq::dump<hosq::json::Writer<>>(doc, output)) return 1;
    std::cout << output << '\n';
  }
}
```

### FlexBuffers writer storage

Keep the document and output string between calls. Use `output.clear()` to
keep the string’s capacity, then call
`hosq::dump<hosq::flexbuffers::Writer<>>(doc, output)`. Passing `*doc` or
`doc.view()` gives the writer only the value.

Both typed documents and `Document<>` keep temporary storage for pending
values and sorting map keys across writes and resets. Larger inputs or
edits can require more space. Destroying the document releases its retained
storage. The
[allocation tables](https://gen740.github.io/hosq-bench/#heap) show calls and
requested bytes for first and repeated writes.

## Borrow a JSON buffer

For in-situ JSON use `Document<>` and `doc.borrow(buffer, size)`.
Keep the exact writable range stable and exclusive through the last use or
reset. Pass the full writable span with at least 64 bytes after the JSON byte count. HOSQ clears those bytes. In-place string decoding can change bytes.
For fixed storage use `Document<StaticDom<N>>` with `json::ZeroAllocReader<Depth>`.
It supports both `assign` and `borrow` and holds the nodes inline. It cannot be moved.

## Project a subtree

Project a DOM into a schema by snapshotting a subtree. The original document
may be destroyed after `assign`.

```cpp
hosq::Document<User> user;
user.assign(root["user"]);
tree.reset();
auto error = hosq::parse<hosq::DomReader>(user);
```

## Command-line and binary input

For command-line input, prepare bytes with `doc.assign(hosq::cli::from_argv(argc, argv))`
and use `hosq::parse<hosq::cli::Reader>(doc)`. The reader infers the schema from
the document. Binary formats can use the same string input with explicit byte
lengths, including embedded zeroes.

## Compare costs

The [format benchmarks](https://gen740.github.io/hosq-bench/#summary) time a fresh document,
including input copy, padding, parsing and destruction. HOSQ typed benchmarks
use document-backed strings and spans.

For [JSON DOM reads](https://gen740.github.io/hosq-bench/#lifecycle), choose the measurement
that matches where your bytes come from.

| Use case | Timed operations |
| --- | --- |
| One document | Construct, `assign`, `parse`, destroy |
| A loop receiving new bytes | `reset`, `assign`, `parse` on the same document |
| Bytes already prepared by the caller | `parse` on an assigned document |

The last measurement still uses an owned, padded buffer. A borrowed writable
buffer has a different lifetime contract. None of these measurements includes
walking the tree or decoding deferred values on access.

The [reuse benchmarks](https://github.com/gen740/hosq-bench/tree/main/studies/document) cover all seven formats.
