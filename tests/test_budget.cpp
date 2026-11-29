#include "budget.h"
#include "check.h"

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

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

void test_open_largest() {
   std::vector<uint32_t> tried;
   const auto open = [&](uint32_t max) {
      return [&tried, max](uint32_t n) {
         tried.push_back(n);
         return n <= max ? std::optional{n} : std::nullopt;
      };
   };
   CHECK(ns::open_largest(4096, open(4096)) == 4096u);
   CHECK((tried == std::vector<uint32_t>{4096}));
   tried.clear();
   CHECK(ns::open_largest(4352, open(2500)) == 2304u);
   CHECK((tried == std::vector<uint32_t>{4352, 3328, 2304}));
   tried.clear();
   CHECK(!ns::open_largest(1280, open(0)));
   CHECK((tried == std::vector<uint32_t>{1280, 256}));
   tried.clear();
   CHECK(!ns::open_largest(0, open(0)));
   CHECK(tried.empty());
}

}

int main() {
   test_parse();
   test_fit();
   test_never_over();
   test_open_largest();
   return 0;
}
