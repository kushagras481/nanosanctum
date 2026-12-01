#include "agent.h"

#include <stdexcept>
#include <utility>

namespace ns {

agent_pool::agent_pool(llama_model *model, const engine_cfg &cfg)
    : vocab_{llama_model_get_vocab(model)}, fmt_{vocab_}, eng_{model, cfg} {}

agent_id agent_pool::open(std::string_view sys) {
   agents_.push_back({fmt_.start(sys)});
   return agents_.size() - 1;
}

bool agent_pool::say(agent_id id, std::string_view msg, uint32_t n_gen) {
   auto &a = agents_.at(id);
   if (a.busy) {
      throw std::logic_error("agent already has a turn in progress");
   }
   auto toks = a.toks;
   fmt_.add_turn(toks, msg);
   const auto req = eng_.submit(toks, n_gen);
   if (!req) {
      return false;
   }
   reqs_.emplace(*req, id);
   a.toks = std::move(toks);
   a.busy = true;
   return true;
}

std::vector<reply> agent_pool::step() {
   std::vector<reply> out;
   for (const auto &ev : eng_.step()) {
      const agent_id id = reqs_.at(ev.req);
      auto &a = agents_[id];
      a.toks.push_back(ev.tok);
      std::string txt;
      if (!ev.eog) {
         auto p = piece(vocab_, ev.tok);
         if (!p) {
            throw std::runtime_error("failed to render token " + std::to_string(ev.tok));
         }
         txt = std::move(*p);
      }
      if (ev.done) {
         fmt_.end_turn(a.toks, ev.eog);
         a.busy = false;
         reqs_.erase(ev.req);
      }
      out.push_back({id, std::move(txt), ev.done});
   }
   return out;
}

}
