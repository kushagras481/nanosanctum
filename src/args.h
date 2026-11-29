#pragma once

#include <charconv>
#include <cstdint>
#include <string_view>
#include <system_error>

namespace ns {

inline bool parse_n(std::string_view s, uint32_t &n, uint32_t min = 1) {
   const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
   return ec == std::errc{} && end == s.data() + s.size() && n >= min;
}

}
