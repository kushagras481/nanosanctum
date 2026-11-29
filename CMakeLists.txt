cmake_minimum_required(VERSION 3.22)
project(nanosanctum LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
   set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
   message(FATAL_ERROR "Missing llama.cpp: run git submodule update --init")
endif()

add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

add_library(ns_opts INTERFACE)
target_compile_features(ns_opts INTERFACE cxx_std_20)
target_compile_options(ns_opts INTERFACE -Wall -Wextra -Wpedantic)

add_library(ns_core STATIC src/kv_ledger.cpp)
target_include_directories(ns_core PUBLIC src)
target_link_libraries(ns_core PUBLIC ns_opts)

add_executable(ns_smoke src/smoke.cpp)
target_link_libraries(ns_smoke PRIVATE ns_opts llama)

enable_testing()
add_executable(test_kv_ledger tests/test_kv_ledger.cpp)
target_link_libraries(test_kv_ledger PRIVATE ns_core)
add_test(NAME kv_ledger COMMAND test_kv_ledger)
