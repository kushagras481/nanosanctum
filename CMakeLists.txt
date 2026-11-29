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

add_library(ns_core STATIC src/kv_ledger.cpp src/scheduler.cpp)
target_include_directories(ns_core PUBLIC src)
target_link_libraries(ns_core PUBLIC ns_opts)

add_library(ns_llama STATIC src/llama_util.cpp)
target_include_directories(ns_llama PUBLIC src)
target_link_libraries(ns_llama PUBLIC ns_opts llama)

add_executable(ns_smoke src/smoke.cpp)
target_link_libraries(ns_smoke PRIVATE ns_llama)

enable_testing()
foreach(t kv_ledger scheduler)
   add_executable(test_${t} tests/test_${t}.cpp)
   target_link_libraries(test_${t} PRIVATE ns_core)
   add_test(NAME ${t} COMMAND test_${t})
endforeach()
