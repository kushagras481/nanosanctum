#pragma once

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

class chat_fmt {
public:
   explicit chat_fmt(const llama_vocab *vocab);

   std::vector<token> start(std::string_view sys) const;
   void add_turn(std::vector<token> &toks, std::string_view msg) const;
   void end_turn(std::vector<token> &toks, bool eog) const;

private:
   token special(std::string_view txt) const;
   void add_raw(std::vector<token> &toks, std::string_view txt) const;
   void add_head(std::vector<token> &toks, std::string_view role) const;
   void add_msg(std::vector<token> &toks, std::string_view role, std::string_view msg) const;

   const llama_vocab *vocab_;
   token bos_;
   token head_;
   token head_end_;
   token eot_;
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
