#pragma once

#include "codec.h"
#include "llama_util.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ns {

class chat_fmt {
public:
   explicit chat_fmt(const llama_vocab *vocab);

   std::vector<token> start(std::string_view sys) const;
   std::vector<token> prompt(const std::vector<chat_msg> &msgs) const;
   void add_turn(std::vector<token> &toks, std::string_view msg) const;
   void end_turn(std::vector<token> &toks, bool eog) const;

private:
   token special(std::string_view txt) const;
   void add_raw(std::vector<token> &toks, std::string_view txt) const;
   void add_head(std::vector<token> &toks, std::string_view role) const;
   void add_msg(std::vector<token> &toks, std::string_view role, std::string_view msg) const;
   void add_reply(std::vector<token> &toks) const;

   const llama_vocab *vocab_;
   token bos_;
   token head_;
   token head_end_;
   token eot_;
};

class llama_codec : public codec {
public:
   explicit llama_codec(const llama_vocab *vocab) : vocab_{vocab}, fmt_{vocab} {}

   std::vector<token> encode(std::string_view txt) const override;
   std::vector<token> chat(const std::vector<chat_msg> &msgs) const override;
   std::optional<std::string> piece(token tok) const override;
   bool valid(token tok) const override;

private:
   const llama_vocab *vocab_;
   chat_fmt fmt_;
};

}
