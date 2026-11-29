#include "agent.h"

#include <stdexcept>
#include <utility>

namespace ns {

namespace {

std::string_view trim(std::string_view s) {
   constexpr std::string_view WS = " \t\r\n\v\f";
   const size_t beg = s.find_first_not_of(WS);
   if (beg == std::string_view::npos) {
      return {};
   }
   return s.substr(beg, s.find_last_not_of(WS) - beg + 1);
}

}

chat_fmt::chat_fmt(const llama_vocab *vocab)
    : vocab_{vocab}, bos_{special("<|begin_of_text|>")}, head_{special("<|start_header_id|>")},
      head_end_{special("<|end_header_id|>")}, eot_{special("<|eot_id|>")} {}

std::vector<token> chat_fmt::start(std::string_view sys) const {
   std::vector<token> toks{bos_};
   add_msg(toks, "system", sys);
   return toks;
}

void chat_fmt::add_turn(std::vector<token> &toks, std::string_view msg) const {
   add_msg(toks, "user", msg);
   add_head(toks, "assistant");
   add_raw(toks, "\n\n");
}

void chat_fmt::end_turn(std::vector<token> &toks, bool eog) const {
   if (eog) {
      toks.back() = eot_;
   }
   else {
      toks.push_back(eot_);
   }
}

token chat_fmt::special(std::string_view txt) const {
   const auto toks = tokenize(vocab_, txt, false, true);
   if (toks.size() != 1) {
      throw std::invalid_argument("model has no " + std::string{txt} + " token");
   }
   return toks.front();
}

void chat_fmt::add_raw(std::vector<token> &toks, std::string_view txt) const {
   const auto raw = tokenize(vocab_, txt, false, false);
   toks.insert(toks.end(), raw.begin(), raw.end());
}

void chat_fmt::add_head(std::vector<token> &toks, std::string_view role) const {
   toks.push_back(head_);
   add_raw(toks, role);
   toks.push_back(head_end_);
}

void chat_fmt::add_msg(std::vector<token> &toks, std::string_view role,
                       std::string_view msg) const {
   add_head(toks, role);
   add_raw(toks, "\n\n" + std::string{trim(msg)});
   toks.push_back(eot_);
}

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
