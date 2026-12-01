#pragma once

#include "codec.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

constexpr ns::token N_VOCAB = 1000;
constexpr ns::token EURO = 300;
constexpr ns::token BAD = 401;
constexpr ns::token SAFE = 500;

class fake_codec : public ns::codec {
public:
   std::vector<ns::token> encode(std::string_view txt) const override {
      std::vector<ns::token> out;
      for (const unsigned char c : txt) {
         out.push_back(c);
      }
      return out;
   }

   std::vector<ns::token> chat(const std::vector<ns::chat_msg> &msgs) const override {
      std::vector<ns::token> out;
      for (const auto &m : msgs) {
         out.push_back(EURO + static_cast<ns::token>(m.role.size()) * 10);
         for (const auto t : encode(m.txt)) {
            out.push_back(t);
         }
      }
      return out;
   }

   std::optional<std::string> piece(ns::token tok) const override {
      switch (tok) {
      case EURO:
         return "\xE2\x82";
      case EURO + 1:
         return "\xAC";
      case EURO + 2:
         return "x";
      case EURO + 3:
         return "\xF0\x9F";
      case BAD:
         return std::nullopt;
      default:
         return std::string(1, static_cast<char>('a' + tok % 26));
      }
   }

   bool valid(ns::token tok) const override { return tok >= 0 && tok < N_VOCAB; }
};
