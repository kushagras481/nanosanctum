#pragma once

#include "scheduler.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ns {

struct event {
   req_id req;
   token tok;
   size_t n_cached;
   bool eog;
   bool done;
};

struct gen_stats {
   uint32_t n_cells = 0;
   uint32_t n_used = 0;
   uint32_t n_committed = 0;
   uint32_t n_idle = 0;
   uint32_t n_shared = 0;
   size_t n_active = 0;
   size_t n_waiting = 0;
   size_t n_nodes = 0;
   cache_stats cache;
};

class gen {
public:
   virtual ~gen() = default;

   [[nodiscard]] virtual std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen,
                                                      bool ignore_eog) = 0;
   virtual std::vector<event> step() = 0;
   virtual bool cancel(req_id req) = 0;
   virtual bool idle() const = 0;
   virtual gen_stats stats() const { return {}; }
};

}
