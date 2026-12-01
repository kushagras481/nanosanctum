#include "check.h"
#include "utf8.h"

#include <iterator>
#include <random>
#include <string>
#include <string_view>

namespace {

using namespace std::string_literals;

const auto BAD = "\xEF\xBF\xBD"s;

std::string whole(std::string_view s) {
   ns::utf8_buf b;
   auto out = b.push(s);
   return out + b.flush();
}

std::string bytes(std::string_view s) {
   ns::utf8_buf b;
   std::string out;
   for (const char c : s) {
      out += b.push({&c, 1});
   }
   return out + b.flush();
}

void test_valid() {
   const std::string cases[] = {
      "", "plain", "\0x"s, "\x7F", "\xC2\x80", "\xDF\xBF", "\xE0\xA0\x80", "\xED\x9F\xBF",
      "\xEE\x80\x80", "\xEF\xBF\xBF", "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF",
      "a\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80!", BAD,
   };
   for (const auto &s : cases) {
      CHECK(whole(s) == s && bytes(s) == s);
   }
}

void test_invalid() {
   const struct {
      std::string in;
      std::string out;
   } cases[] = {
      {"\x80", BAD},
      {"\xC0\xAF", BAD + BAD},
      {"\xC1\xBF", BAD + BAD},
      {"\xE0\x9F\xBF", BAD + BAD + BAD},
      {"\xED\xA0\x80", BAD + BAD + BAD},
      {"\xF0\x8F\xBF\xBF", BAD + BAD + BAD + BAD},
      {"\xF4\x90\x80\x80", BAD + BAD + BAD + BAD},
      {"\xF5", BAD},
      {"\xF5\x80\x80\x80", BAD + BAD + BAD + BAD},
      {"\xFF", BAD},
      {"\xC3(", BAD + "("},
      {"\xE2\x82(", BAD + "("},
      {"\xF0\x9F\x98(", BAD + "("},
      {"\xE2\x82\xE2\x82\xAC", BAD + "\xE2\x82\xAC"},
      {"\xF0\x9F\xC3\xA9", BAD + "\xC3\xA9"},
      {"a\xC3", "a" + BAD},
      {"a\xE2\x82", "a" + BAD},
      {"a\xF0\x9F\x98", "a" + BAD},
   };
   for (const auto &c : cases) {
      CHECK(whole(c.in) == c.out && bytes(c.in) == c.out);
   }
}

void test_hold() {
   ns::utf8_buf b;
   CHECK(b.push("ok \xF0") == "ok ");
   CHECK(b.push("\x9F").empty() && b.push("").empty() && b.push("\x98").empty());
   CHECK(b.push("\x80 \xE2\x82") == "\xF0\x9F\x98\x80 ");
   CHECK(b.push("x") == BAD + "x");
   CHECK(b.flush().empty());
   CHECK(b.push("\xC3").empty() && b.flush() == BAD && b.flush().empty());
   CHECK(b.push("\xA9") == BAD);
}

void test_splits() {
   const std::string parts[] = {"a", "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "\xED\xA0",
                                "\x80", "\xC3", "\xE2\x82", "\xF0\x9F", "\xFF", "\xE0", "\xF4"};
   std::mt19937 rng{1};
   for (int i = 0; i < 20000; i++) {
      std::string in;
      const size_t n = rng() % 12;
      for (size_t k = 0; k < n; k++) {
         const std::string raw(1, static_cast<char>(rng()));
         in += rng() % 4 ? parts[rng() % std::size(parts)] : raw;
      }
      const auto want = whole(in);
      CHECK(whole(want) == want && bytes(in) == want);
      ns::utf8_buf b;
      std::string out;
      for (size_t pos = 0; pos < in.size();) {
         const size_t len = 1 + rng() % 5;
         out += b.push(std::string_view{in}.substr(pos, len));
         CHECK(whole(out) == out);
         pos += len;
      }
      CHECK(out + b.flush() == want);
   }
}

}

int main() {
   test_valid();
   test_invalid();
   test_hold();
   test_splits();
   return 0;
}
