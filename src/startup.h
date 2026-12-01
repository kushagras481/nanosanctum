#pragma once

#include "engine.h"

#include <cstdint>

namespace ns {

constexpr uint64_t MB = 1'000'000;

void print_mem(const char *stage);
[[nodiscard]] bool warm_up(engine &e);

}
