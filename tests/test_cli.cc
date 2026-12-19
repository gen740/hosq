#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "hosq/format/cli/reader.hh"
#include "hosq/format/json/reader.hh"
#include "hosq/format/json/writer.hh"
#include "hosq/format/toml/reader.hh"
#include "hosq/format/yaml/reader.hh"
#include "hosq/hosq.hh"
#include "support/cursor_values.hh"

namespace {

using namespace hosq;
namespace t = hosq::types;
namespace cli = hosq::cli;

struct SimpleConfig {
  hosq::Optional<"host", cursor_test::Text> host;
  hosq::Optional<"port", t::Uint16> port;
  hosq::Optional<"verbose", t::Bool> verbose;
  hosq::Optional<"include", cursor_test::List<cursor_test::Text>> include;
};

struct FullApp {
  cli::Desc<"Bind address", cli::Short<'H', hosq::Optional<"host", cursor_test::Text>>> host;
  cli::Desc<"Listen port", cli::Short<'p', hosq::Optional<"port", t::Uint16>>> port;
  cli::Desc<"Verbose output", cli::Short<'v', hosq::Optional<"verbose", t::Bool>>> verbose;
  cli::Desc<"Worker count", cli::Short<'j', hosq::Optional<"jobs", t::Int32>>> jobs;
  cli::Positional<hosq::Optional<"files", cursor_test::List<cursor_test::Text>>> files;
};

TEST(CliReader, ParseSchemalessLongOptionsAndRepeatedArray) {
  SimpleConfig cfg;
  const auto err = hosq::detail::parse_value<cli::Reader<>>(
      cfg, "--host=localhost --port 8080 --verbose --include a --include b");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*cfg.host, "localhost");
  EXPECT_EQ(*cfg.port, 8080U);
  EXPECT_EQ(*cfg.verbose, true);
  EXPECT_EQ(*cfg.include, (std::vector<std::string>{"a", "b"}));
}

TEST(CliReader, ParseSchemaAwareShortOptionsClustersAndPositionals) {
  FullApp app;
  const auto err =
      hosq::detail::parse_value<cli::Reader<FullApp>>(app, "-H 0.0.0.0 -p 9000 -vj4 a.json b.json");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*app.host, "0.0.0.0");
  EXPECT_EQ(*app.port, 9000U);
  EXPECT_EQ(*app.verbose, true);
  EXPECT_EQ(*app.jobs, 4);
  EXPECT_EQ(*app.files, (std::vector<std::string>{"a.json", "b.json"}));
}

TEST(CliReader, HandlesNegatedFlagQuotesDoubleDashAndFromArgv) {
  FullApp app;
  const std::array argv = {"mytool", "--no-verbose", "--host", "127.0.0.1", "--", "-weird name", ""};
  const std::string line = cli::from_argv(argv.size(), argv.data());
  const auto err = hosq::detail::parse_value<cli::Reader<FullApp>>(app, line);
  ASSERT_FALSE(err) << err.detail << " line=" << line;
  EXPECT_EQ(*app.verbose, false);
  EXPECT_EQ(*app.host, "127.0.0.1");
  EXPECT_EQ(*app.files, (std::vector<std::string>{"-weird name", ""}));
}

TEST(CliReader, SameSchemaDecodesFromTomlAndCli) {
  FullApp from_toml;
  const auto err1 = hosq::detail::parse_value<toml::Reader<>>(
      from_toml, "host = \"10.0.0.1\"\nport = 3000\njobs = 8\n");
  ASSERT_FALSE(err1) << err1.detail;
  EXPECT_EQ(*from_toml.host, "10.0.0.1");
  EXPECT_EQ(*from_toml.port, 3000U);
  EXPECT_EQ(*from_toml.jobs, 8);

  FullApp from_cli;
  const auto err2 =
      hosq::detail::parse_value<cli::Reader<FullApp>>(from_cli, "-H 10.0.0.1 -p3000 -j 8");
  ASSERT_FALSE(err2) << err2.detail;
  EXPECT_EQ(*from_cli.host, "10.0.0.1");
  EXPECT_EQ(*from_cli.port, 3000U);
  EXPECT_EQ(*from_cli.jobs, 8);
}

TEST(CliReader, SupportsDottedNestedOptionsAndHelpGeneration) {
  struct Db {
    hosq::Optional<"host", cursor_test::Text> host;
    hosq::Optional<"port", t::Uint16> port;
  };

  struct Nested {
    hosq::Default<"db", Elem<scan::object | decode::to<Db> | store::assign, encode::value>> db{Db{}};
  };

  Nested n;
  const auto err =
      hosq::detail::parse_value<cli::Reader<Nested>>(n, "--db.host db.local --db.port 5432");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*n.db.host, "db.local");
  EXPECT_EQ(*n.db.port, 5432U);

  const std::string text = cli::help<FullApp>("mytool", "Fast CLI processor");
  EXPECT_NE(text.find("Usage: mytool [OPTIONS] [files...]"), std::string::npos);
  EXPECT_NE(text.find("-p, --port <number>"), std::string::npos);
  EXPECT_NE(text.find("Listen port"), std::string::npos);
}

TEST(CliReader, PlainRequiredTypesWorkAcrossJsonTomlAndCli) {
  struct PlainConfig {
    cli::Short<'H', hosq::Field<"host", cursor_test::Text>> host;
    cli::Short<'p', hosq::Field<"port", t::Uint16>> port;
    cli::Short<'v', hosq::Field<"verbose", t::Bool>> verbose;
    cli::Positional<hosq::Field<"files", cursor_test::List<cursor_test::Text>>> files;
  };

  PlainConfig from_json;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(
      from_json, R"({"host":"127.0.0.1","port":8080,"verbose":true,"files":["a.txt"]})"));
  EXPECT_EQ(*from_json.host, "127.0.0.1");
  EXPECT_EQ(*from_json.port, 8080U);
  EXPECT_TRUE(*from_json.verbose);
  EXPECT_EQ(*from_json.files, (std::vector<std::string>{"a.txt"}));

  PlainConfig from_toml;
  ASSERT_FALSE(
      hosq::detail::parse_value<toml::Reader<>>(from_toml,
                                                "host = \"127.0.0.1\"\nport = 8080\nverbose = "
                                                "true\nfiles = [\"a.txt\"]\n"));
  EXPECT_EQ(*from_toml.host, "127.0.0.1");
  EXPECT_EQ(*from_toml.port, 8080U);

  // Out-of-order CLI flags are emitted in schema declaration order.
  PlainConfig from_cli;
  const auto err = hosq::detail::parse_value<cli::Reader<PlainConfig>>(
      from_cli, "-v -p 8080 a.txt --host 127.0.0.1");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_EQ(*from_cli.host, "127.0.0.1");
  EXPECT_EQ(*from_cli.port, 8080U);
  EXPECT_TRUE(*from_cli.verbose);
  EXPECT_EQ(*from_cli.files, (std::vector<std::string>{"a.txt"}));
}

TEST(CliReader, UnifiedFieldAliasWorksAcrossJsonTomlYamlAndCli) {
  struct User {
    hosq::Field<"id", t::Uint64, t::alias<"i", "uid">> id;
    hosq::Field<"name", cursor_test::Text, t::alias<"n">> name;
  };

  // JSON accepts canonical keys or any alias, and always encodes canonical keys.
  User from_json;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(from_json, R"({"i":42,"n":"alice"})"));
  EXPECT_EQ(*from_json.id, 42U);
  EXPECT_EQ(*from_json.name, "alice");

  std::string encoded;
  ASSERT_FALSE(hosq::dump<json::Writer<>>(from_json, encoded));
  EXPECT_EQ(encoded, R"({"id":42,"name":"alice"})");

  // TOML accepts aliases too.
  User from_toml;
  ASSERT_FALSE(hosq::detail::parse_value<toml::Reader<>>(from_toml, "uid = 7\nn = \"bob\"\n"));
  EXPECT_EQ(*from_toml.id, 7U);
  EXPECT_EQ(*from_toml.name, "bob");

  // YAML accepts aliases too.
  User from_yaml;
  ASSERT_FALSE(hosq::detail::parse_value<yaml::Reader<>>(from_yaml, "i: 99\nname: carol\n"));
  EXPECT_EQ(*from_yaml.id, 99U);
  EXPECT_EQ(*from_yaml.name, "carol");

  // CLI deduces cli::Reader<User>, treats 1-char alias as -i/-n and multi-char
  // alias as --uid, in any order.
  User from_cli_short;
  ASSERT_FALSE(hosq::detail::parse_value<cli::Reader<User>>(from_cli_short, "-n dave -i 123"));
  EXPECT_EQ(*from_cli_short.id, 123U);
  EXPECT_EQ(*from_cli_short.name, "dave");

  User from_cli_long;
  ASSERT_FALSE(hosq::detail::parse_value<cli::Reader<User>>(from_cli_long, "--uid=55 --name eve"));
  EXPECT_EQ(*from_cli_long.id, 55U);
  EXPECT_EQ(*from_cli_long.name, "eve");

  const std::string help_text = cli::help<User>("userctl");
  EXPECT_NE(help_text.find("-i, --id <number>"), std::string::npos);
  EXPECT_NE(help_text.find("-n, --name <string>"), std::string::npos);
}

TEST(CliReader, OptionalAliasRejectsDuplicateCanonicalAndAliasKey) {
  struct OptUser {
    hosq::Optional<"id", t::Uint64, t::alias<"i">> id;
    hosq::Optional<"name", cursor_test::Text, t::alias<"n">> name;
  };

  OptUser u;
  ASSERT_FALSE(hosq::detail::parse_value<json::FastReader<>>(u, R"({"n":"zoe"})"));
  EXPECT_FALSE(u.id.has_value());
  EXPECT_EQ(*u.name, "zoe");

  OptUser dup;
  EXPECT_TRUE(hosq::detail::parse_value<json::FastReader<>>(dup, R"({"id":1,"i":2})"));

  OptUser from_cli;
  ASSERT_FALSE(hosq::detail::parse_value<cli::Reader<OptUser>>(from_cli, "-i 9"));
  EXPECT_EQ(*from_cli.id, 9U);
  EXPECT_FALSE(from_cli.name.has_value());
}

TEST(CliReader, ClustersAndLongOptionsKeepArgumentBoundaries) {
  FullApp app;
  auto err = detail::parse_value<cli::Reader<FullApp>>(
      app, R"(-vj=-12 --host= --port 9000 "a b" c\ d 'e\f' -- -v)");
  ASSERT_FALSE(err) << err.detail;
  EXPECT_TRUE(*app.verbose);
  EXPECT_EQ(*app.jobs, -12);
  EXPECT_EQ(*app.host, "");
  EXPECT_EQ(*app.port, 9000U);
  EXPECT_EQ(*app.files, (std::vector<std::string>{"a b", "c d", "e\\f", "-v"}));
}

TEST(CliReader, PendingStringViewsSurviveArgumentGrowth) {
  FullApp app;
  const std::string long_name(4096, 'p');
  std::string input = "-H 'a b' -- " + long_name;
  for (int i = 0; i < 100; ++i) input += " 'x y' plain";
  auto error = detail::parse_value<cli::Reader<FullApp>>(app, input);
  ASSERT_FALSE(error) << error.detail;
  input.assign(input.size(), 'z');
  EXPECT_EQ(*app.host, "a b");
  const auto& values = *app.files;
  ASSERT_TRUE(values.has_value());
  const auto& files = *values;
  ASSERT_EQ(files.size(), 201u);
  EXPECT_EQ(files.front(), long_name);
  EXPECT_EQ(files[199], "x y");
  EXPECT_EQ(files.back(), "plain");
}

TEST(CliReader, ReportsTheOffendingShortOptionWithinACluster) {
  FullApp app;
  const auto missing = detail::parse_value<cli::Reader<FullApp>>(app, "-vj");
  EXPECT_EQ(missing.code, ErrorCode::unexpected_eof);
  EXPECT_EQ(missing.offset, 2u);
  EXPECT_EQ(missing.detail, "missing value for short CLI option");
  const auto unknown = detail::parse_value<cli::Reader<FullApp>>(app, "  -vz");
  EXPECT_EQ(unknown.code, ErrorCode::unknown_member);
  EXPECT_EQ(unknown.offset, 4u);
}

TEST(CliReader, RejectsMalformedInputs) {
  FullApp app;
  EXPECT_TRUE(hosq::detail::parse_value<cli::Reader<FullApp>>(app, "--host \"unterminated"));
  EXPECT_TRUE(hosq::detail::parse_value<cli::Reader<FullApp>>(app, "--port"));
  EXPECT_TRUE(hosq::detail::parse_value<cli::Reader<FullApp>>(app, "-z"));
  EXPECT_TRUE(hosq::detail::parse_value<cli::Reader<FullApp>>(app, "--port notanumber"));
}

}  // namespace
