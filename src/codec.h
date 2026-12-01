#pragma once

#include "gen.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ns {

struct chat_msg {
   std::string role;
   std::string txt;
   bool operator==(const chat_msg &) const = default;
};

class codec {
public:
   virtual ~codec() = default;

   virtual std::vector<token> encode(std::string_view txt) const = 0;
   virtual std::vector<token> chat(const std::vector<chat_msg> &msgs) const = 0;
   virtual std::optional<std::string> piece(token tok) const = 0;
   virtual bool valid(token tok) const = 0;
};

}
