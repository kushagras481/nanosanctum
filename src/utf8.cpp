#include "utf8.h"

#include <cstddef>

namespace ns {

namespace {

constexpr std::string_view BAD = "\xEF\xBF\xBD";

enum class kind { ok, part, bad };

struct unit {
   size_t len;
   kind k;
};

unit first(std::string_view s) {
   const auto at = [&](size_t i) { return static_cast<unsigned char>(s[i]); };
   const unsigned char c = at(0);
   if (c < 0x80) {
      return {1, kind::ok};
   }
   if (c < 0xC2 || c > 0xF4) {
      return {1, kind::bad};
   }
   const size_t n = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
   unsigned char lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
   unsigned char hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
   for (size_t i = 1; i < n; i++) {
      if (i == s.size()) {
         return {i, kind::part};
      }
      if (at(i) < lo || at(i) > hi) {
         return {i, kind::bad};
      }
      lo = 0x80;
      hi = 0xBF;
   }
   return {n, kind::ok};
}

}

std::string utf8_buf::push(std::string_view in) {
   buf_ += in;
   std::string out;
   size_t pos = 0;
   while (pos < buf_.size()) {
      const auto u = first(std::string_view{buf_}.substr(pos));
      if (u.k == kind::part) {
         break;
      }
      out += u.k == kind::ok ? std::string_view{buf_}.substr(pos, u.len) : BAD;
      pos += u.len;
   }
   buf_.erase(0, pos);
   return out;
}

std::string utf8_buf::flush() {
   const std::string out{buf_.empty() ? std::string_view{} : BAD};
   buf_.clear();
   return out;
}

}
