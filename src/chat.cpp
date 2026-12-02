#include "chat.h"

#include <stdexcept>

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

std::vector<token> chat_fmt::prompt(const std::vector<chat_msg> &msgs) const {
   std::vector<token> toks{bos_};
   for (const auto &m : msgs) {
      add_msg(toks, m.role == "tool" ? "ipython" : m.role, m.txt);
   }
   add_reply(toks);
   return toks;
}

void chat_fmt::add_turn(std::vector<token> &toks, std::string_view msg) const {
   add_msg(toks, "user", msg);
   add_reply(toks);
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

void chat_fmt::add_reply(std::vector<token> &toks) const {
   add_head(toks, "assistant");
   add_raw(toks, "\n\n");
}

std::vector<token> llama_codec::encode(std::string_view txt) const {
   return tokenize(vocab_, txt);
}

std::vector<token> llama_codec::chat(const std::vector<chat_msg> &msgs) const {
   return fmt_.prompt(msgs);
}

std::optional<std::string> llama_codec::piece(token tok) const {
   return ns::piece(vocab_, tok);
}

bool llama_codec::valid(token tok) const {
   return tok >= 0 && tok < llama_vocab_n_tokens(vocab_);
}

}
