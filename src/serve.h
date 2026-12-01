#pragma once

#include "http.h"

#include <chrono>
#include <cstddef>

namespace ns {

void block_signals();

[[nodiscard]] bool serve(gen &g, const codec &cdc, size_t max_jobs, const http_cfg &cfg,
                         std::chrono::milliseconds grace);

}
