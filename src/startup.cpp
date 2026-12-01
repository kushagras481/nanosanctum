#include "startup.h"

#include "budget.h"

#include <cstdio>
#include <vector>

namespace ns {

namespace {

constexpr uint32_t N_WARM = 64;

}

void print_mem(const char *stage) {
   if (const auto mem = read_mem()) {
      std::fprintf(stderr, "mem %s used=%llu\n", stage,
                   static_cast<unsigned long long>(mem->used()));
   }
}

bool warm_up(engine &e) {
   if (!e.submit(std::vector<token>(N_WARM, 100), 2, true)) {
      return false;
   }
   while (!e.idle()) {
      e.step();
   }
   return true;
}

}
