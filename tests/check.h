#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define CHECK(x)                                                                                   \
   do {                                                                                            \
      if (!(x)) {                                                                                  \
         std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                              \
         std::exit(1);                                                                             \
      }                                                                                            \
   } while (0)

template <class F> bool throws(F f) {
   try {
      f();
   }
   catch (const std::logic_error &) {
      return true;
   }
   return false;
}
