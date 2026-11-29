#pragma once

#include "kv_ledger.h"

#include <cstdint>

namespace ns {

class kv_mem {
public:
   virtual ~kv_mem() = default;

   virtual void copy(seq_id src, seq_id dst, uint32_t p0, uint32_t p1) = 0;
   virtual void remove(seq_id seq, uint32_t p0, uint32_t p1) = 0;
   virtual void clear(seq_id seq) = 0;
};

}
