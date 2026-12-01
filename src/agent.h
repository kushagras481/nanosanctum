#pragma once

#include "chat.h"
#include "engine.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ns {

using agent_id = size_t;

struct reply {
   agent_id agent;
   std::string txt;
   bool done;
};

class agent_pool {
public:
   agent_pool(llama_model *model, const engine_cfg &cfg);

   agent_id open(std::string_view sys);
   [[nodiscard]] bool say(agent_id id, std::string_view msg, uint32_t n_gen);
   std::vector<reply> step();

   bool idle() const { return eng_.idle(); }
   const std::vector<token> &history(agent_id id) const { return agents_.at(id).toks; }
   const scheduler &sched() const { return eng_.sched(); }

private:
   struct agent {
      std::vector<token> toks;
      bool busy = false;
   };

   const llama_vocab *vocab_;
   chat_fmt fmt_;
   engine eng_;
   std::vector<agent> agents_;
   std::unordered_map<req_id, agent_id> reqs_;
};

}
