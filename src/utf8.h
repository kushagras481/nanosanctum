#pragma once

#include <string>
#include <string_view>

namespace ns {

class utf8_buf {
public:
   std::string push(std::string_view in);
   std::string flush();

private:
   std::string buf_;
};

}
