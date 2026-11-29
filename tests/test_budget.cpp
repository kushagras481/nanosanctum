#include "budget.h"
#include "check.h"

#include <cstdint>
#include <sstream>
#include <string>

namespace {

constexpr uint64_t MIB = 1024 * 1024;
constexpr uint64_t CELL = 112 * 1024;

std::optional<ns::sys_mem> parse(const std::string &txt) {
   std::istringstream in{txt};
   return ns::parse_mem(in);
}

void test_parse() {
   const auto m = parse("MemTotal:        7802000 kB\n"
                        "MemFree:         5264384 kB\n"
                        "MemAvailable:    6114304 kB\n"
                        "HugePages_Total:       0\n");
   CHECK(m && m->total == 7802000ULL * 1024 && m->avail == 6114304ULL * 1024);
   CHECK(m->used() == (7802000ULL - 6114304ULL) * 1024);

   CHECK(!parse(""));
   CHECK(!parse("MemTotal: 100 kB\n"));
   CHECK(!parse("MemAvailable: 100 kB\n"));
   CHECK(!parse("MemTotal: 100 kB\nMemAvailable: 101 kB\n"));
   CHECK(!parse("MemTotal: x kB\nMemAvailable: 50 kB\n"));
   CHECK(!parse("MemTotal: 100 MB\nMemAvailable: 50 kB\n"));
}

void test_fit() {
   CHECK(ns::fit_cells(1024 * CELL, 0, CELL, 4096) == 1024);
   CHECK(ns::fit_cells(1024 * CELL - 1, 0, CELL, 4096) == 768);
   CHECK(ns::fit_cells(1024 * CELL + 255 * CELL, 0, CELL, 4096) == 1024);
   CHECK(ns::fit_cells(1024 * CELL, 256 * CELL, CELL, 4096) == 768);
   CHECK(ns::fit_cells(1024 * CELL, 0, CELL, 1000) == 768);
   CHECK(ns::fit_cells(255 * CELL, 0, CELL, 4096) == 0);
   CHECK(ns::fit_cells(CELL, CELL, CELL, 4096) == 0);
   CHECK(ns::fit_cells(CELL, 2 * CELL, CELL, 4096) == 0);
   CHECK(ns::fit_cells(CELL, 0, 0, 4096) == 0);
   CHECK(ns::fit_cells(UINT64_MAX, 0, 1, UINT32_MAX) == UINT32_MAX - 255);
}

void test_never_over() {
   for (uint64_t used = 0; used < 7000 * MIB; used += 37 * MIB + 12345) {
      const uint64_t limit = 7'000'000'000;
      const uint32_t n = ns::fit_cells(limit, used, CELL, 131072);
      CHECK(n % ns::CELL_STEP == 0);
      CHECK(n == 0 || used + n * CELL <= limit);
      CHECK(used + (n + ns::CELL_STEP) * CELL > limit);
   }
}

}

int main() {
   test_parse();
   test_fit();
   test_never_over();
   return 0;
}
