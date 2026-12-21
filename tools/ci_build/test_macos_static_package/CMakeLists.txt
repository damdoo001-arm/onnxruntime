# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Use a fresh prefix for a completed universal static build and put dependencies on CMAKE_PREFIX_PATH.
# cmake --install <build> --config Release --prefix <prefix>
# cmake -S tools/ci_build/test_macos_static_package -B <test> -DORT_INSTALL_PREFIX=<prefix>
# cmake --build <test> --config Release
cmake_minimum_required(VERSION 3.28)
set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")
project(ort_static_consumer LANGUAGES CXX)

if(NOT IS_DIRECTORY "${ORT_INSTALL_PREFIX}")
  message(FATAL_ERROR "Set ORT_INSTALL_PREFIX to the universal static installation")
endif()
unset(onnxruntime_DIR CACHE)
set(CMAKE_DISABLE_FIND_PACKAGE_cpuinfo TRUE)
find_package(onnxruntime CONFIG REQUIRED PATHS "${ORT_INSTALL_PREFIX}" NO_DEFAULT_PATH)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/main.cc" [=[
#include <onnxruntime/onnxruntime_c_api.h>
int main() { return OrtGetApiBase()->GetApi(ORT_API_VERSION) == nullptr; }
]=])
add_executable(consumer "${CMAKE_CURRENT_BINARY_DIR}/main.cc")
unset(ORT_INCLUDE_DIR CACHE)
find_path(ORT_INCLUDE_DIR onnxruntime/onnxruntime_c_api.h
  PATHS "${ORT_INSTALL_PREFIX}/include" NO_DEFAULT_PATH NO_CACHE REQUIRED)
target_include_directories(consumer PRIVATE "${ORT_INCLUDE_DIR}")
target_link_libraries(consumer PRIVATE onnxruntime::onnxruntime)
foreach(arch IN ITEMS arm64 x86_64)
  if(NOT TARGET onnxruntime::onnxruntime_mlas_${arch})
    message(FATAL_ERROR "Missing installed MLAS target for ${arch}")
  endif()
  add_custom_command(TARGET consumer POST_BUILD
    COMMAND lipo "$<TARGET_FILE:onnxruntime::onnxruntime_mlas_${arch}>" -verify_arch "${arch}"
    COMMAND lipo "$<TARGET_FILE:consumer>" -verify_arch "${arch}" VERBATIM)
endforeach()
