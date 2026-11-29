#include "budget.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

namespace ns {

std::optional<sys_mem> parse_mem(std::istream &in) {
   std::optional<uint64_t> total;
   std::optional<uint64_t> avail;
   std::string line;
   while (std::getline(in, line)) {
      std::istringstream ss{line};
      std::string key;
      std::string unit;
      uint64_t kib = 0;
      if (!(ss >> key >> kib >> unit) || unit != "kB") {
         continue;
      }
      if (key == "MemTotal:") {
         total = kib * 1024;
      }
      else if (key == "MemAvailable:") {
         avail = kib * 1024;
      }
   }
   if (!total || !avail || *avail > *total) {
      return std::nullopt;
   }
   return sys_mem{*total, *avail};
}

std::optional<sys_mem> read_mem() {
   std::ifstream in{"/proc/meminfo"};
   return parse_mem(in);
}

uint32_t fit_cells(uint64_t limit, uint64_t used, uint64_t cell, uint32_t max) {
   if (cell == 0 || used >= limit) {
      return 0;
   }
   const uint64_t n = std::min<uint64_t>((limit - used) / cell, max);
   return static_cast<uint32_t>(n - n % CELL_STEP);
}

}
