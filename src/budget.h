#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>

namespace ns {

constexpr uint32_t CELL_STEP = 256;

struct sys_mem {
   uint64_t total;
   uint64_t avail;

   uint64_t used() const { return total - avail; }
};

std::optional<sys_mem> parse_mem(std::istream &in);
std::optional<sys_mem> read_mem();

uint32_t fit_cells(uint64_t limit, uint64_t used, uint64_t cell, uint32_t max);

}
