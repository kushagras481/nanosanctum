#include "server_opts.h"

#include "args.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string_view>

namespace ns {

namespace {

struct num {
   std::string_view name;
   uint32_t server_opts::*val;
   uint32_t min;
};

constexpr num NUMS[] = {
   {"--port", &server_opts::port, 0},
   {"--ctx", &server_opts::n_ctx, 1},
   {"--slots", &server_opts::n_slots, 1},
   {"--batch", &server_opts::n_batch, 1},
   {"--prefill", &server_opts::n_prefill, 1},
   {"--hold", &server_opts::n_hold, 0},
   {"--jobs", &server_opts::max_jobs, 1},
   {"--limit-mb", &server_opts::limit_mb, 1},
   {"--reserve-mb", &server_opts::reserve_mb, 0},
};

}

std::optional<server_opts> parse_server_opts(std::span<const char *const> args) {
   if (args.empty() || std::string_view{args[0]}.starts_with("--")) {
      return std::nullopt;
   }
   server_opts o;
   o.model = args[0];
   bool limit = false;
   bool reserve = false;
   for (size_t i = 1; i < args.size(); i++) {
      const std::string_view name{args[i]};
      if (name == "--no-join") {
         o.join = false;
         continue;
      }
      const auto it = std::ranges::find(NUMS, name, &num::name);
      if (it == std::end(NUMS) || ++i == args.size() || !parse_n(args[i], o.*it->val, it->min)) {
         return std::nullopt;
      }
      limit |= it->val == &server_opts::limit_mb;
      reserve |= it->val == &server_opts::reserve_mb;
   }
   if (o.port > UINT16_MAX || limit != reserve) {
      return std::nullopt;
   }
   return o;
}

}
