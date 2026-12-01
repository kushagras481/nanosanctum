#pragma once

#include "scheduler.h"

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

class gen {
public:
   virtual ~gen() = default;

   [[nodiscard]] virtual std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen,
                                                      bool ignore_eog) = 0;
   virtual std::vector<event> step() = 0;
   virtual bool cancel(req_id req) = 0;
   virtual bool idle() const = 0;
};

}
