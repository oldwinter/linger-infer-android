cmake_minimum_required(VERSION 3.22.1)
project(linger_infer_android VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
option(GGML_CPU_KLEIDIAI "Enable Arm KleidiAI dispatch" ON)
option(GGML_VULKAN "Enable Vulkan compute backend" ON)
option(LINGER_ENABLE_LLAMA "Build the pinned llama.cpp implementation" OFF)
option(LINGER_BUILD_HEXAGON_PLUGIN "Build optional Qualcomm Hexagon HTP dynamic plugin (libggml-hexagon.so) and QDSP6 v73-v85 skels" OFF)
set(LINGER_LLAMA_CPP_COMMIT "0376b39f91ade6d482b3a863771cb18114c6fa9e" CACHE STRING "Pinned MIT llama.cpp commit")
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
  message(FATAL_ERROR "Pinned llama.cpp submodule is missing. Clone with --recursive.")
endif()
set(ANDROID_PLATFORM android-29 CACHE STRING "Minimum Android API (Vulkan 1.1 symbols)")
set(ANDROID_ABI arm64-v8a CACHE STRING "Android ABI")
set(LINGER_VULKAN_HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Vulkan-Headers" CACHE PATH "Pinned Khronos Vulkan-Headers checkout")
if(NOT EXISTS "${LINGER_VULKAN_HEADERS_DIR}/include/vulkan/vulkan.hpp")
  message(FATAL_ERROR "Vulkan-Headers with vulkan.hpp is required at ${LINGER_VULKAN_HEADERS_DIR}")
endif()
# ggml-vulkan needs Vulkan-Hpp and recent cooperative-matrix declarations. Keep
# headers from the pinned Khronos checkout while linking the platform Vulkan ABI.
set(Vulkan_INCLUDE_DIR "${LINGER_VULKAN_HEADERS_DIR}/include" CACHE PATH "Vulkan header directory" FORCE)
set(Vulkan_INCLUDE_DIRS "${LINGER_VULKAN_HEADERS_DIR}/include" CACHE PATH "Vulkan header directories" FORCE)
include_directories(SYSTEM "${Vulkan_INCLUDE_DIR}")
if(ANDROID)
  # NDK sysroots keep the Vulkan loader under an API-level directory. Prefer
  # the requested android-29 ABI, with the parent directory as a compatibility
  # fallback for older NDK layouts.
  if(DEFINED ANDROID_PLATFORM_LEVEL)
    set(_linger_android_api "${ANDROID_PLATFORM_LEVEL}")
  else()
    string(REGEX REPLACE "^android-" "" _linger_android_api "${ANDROID_PLATFORM}")
  endif()
  find_library(LINGER_ANDROID_VULKAN_LIBRARY
    NAMES vulkan
    PATHS
      "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-android/${_linger_android_api}"
      "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-android"
    NO_DEFAULT_PATH)
  if(LINGER_ANDROID_VULKAN_LIBRARY)
    set(Vulkan_LIBRARY "${LINGER_ANDROID_VULKAN_LIBRARY}" CACHE FILEPATH "Android NDK Vulkan loader" FORCE)
  endif()
endif()
set(Vulkan_GLSLC_EXECUTABLE "" CACHE FILEPATH "Host glslc used for Vulkan shader generation")
if(NOT Vulkan_GLSLC_EXECUTABLE AND DEFINED ENV{VULKAN_GLSLC_EXECUTABLE})
  set(Vulkan_GLSLC_EXECUTABLE "$ENV{VULKAN_GLSLC_EXECUTABLE}" CACHE FILEPATH "Host glslc used for Vulkan shader generation" FORCE)
endif()
if(NOT Vulkan_GLSLC_EXECUTABLE)
  find_program(Vulkan_GLSLC_EXECUTABLE NAMES glslc)
endif()
if(LINGER_ENABLE_LLAMA AND GGML_VULKAN AND NOT Vulkan_GLSLC_EXECUTABLE)
  message(FATAL_ERROR "Vulkan_GLSLC_EXECUTABLE must point to a host glslc binary for Android cross-compilation")
endif()
if(LINGER_ENABLE_LLAMA)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  # Android uses ggml's pthread thread pool. OpenMP would add a dynamic libomp
  # DT_NEEDED dependency and compete with the Prime/Big affinity selector.
  set(GGML_OPENMP OFF CACHE BOOL "Disable OpenMP for Android" FORCE)
  # Hexagon is built strictly as an optional dynamic plugin so core builds stay
  # 100% independent of libcdsprpc.so and Hexagon SDK.
  set(GGML_HEXAGON OFF CACHE BOOL "Hexagon is built via LINGER_BUILD_HEXAGON_PLUGIN" FORCE)
  set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
  add_subdirectory(third_party/llama.cpp ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)
endif()

set(LINGER_INFER_SOURCES
  src/engine.cpp
  src/prompt_utils.cpp
  src/flash_moe/sha256.cpp
  src/flash_moe/gguf_reader.cpp
  src/flash_moe/expert_pack.cpp
  src/flash_moe/block_io.cpp
  src/flash_moe/elastic_cache.cpp
  src/flash_moe/les_scheduler.cpp
  src/flash_moe/flash_moe_runtime.cpp
  src/engram/engram_store.cpp
  src/speculative/speculative_decoder.cpp
  src/hexagon/htp_runtime.cpp
)

add_library(linger_infer SHARED ${LINGER_INFER_SOURCES})
target_include_directories(linger_infer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(linger_infer PRIVATE LINGER_INFER_ENGINE_VERSION=\"${PROJECT_VERSION}\")
target_link_libraries(linger_infer PRIVATE ${CMAKE_DL_LIBS})
if(GGML_CPU_KLEIDIAI)
  target_compile_definitions(linger_infer PRIVATE GGML_CPU_KLEIDIAI=1)
endif()
if(GGML_VULKAN)
  target_compile_definitions(linger_infer PRIVATE GGML_VULKAN=1)
endif()
if(LINGER_ENABLE_LLAMA)
  target_compile_definitions(linger_infer PRIVATE LINGER_WITH_LLAMA=1)
  target_include_directories(linger_infer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/tools/mtmd)
  # Retain all ggml-base C API symbols in liblinger_infer.so so an optional
  # dynamically loaded libggml-hexagon.so shares the exact single ggml-base
  # instance (preserving multi-buffer identity and unified logging).
  if(APPLE)
    target_link_libraries(linger_infer PRIVATE
      -Wl,-force_load,$<TARGET_FILE:ggml-base>
      llama mtmd)
    add_dependencies(linger_infer ggml-base)
  else()
    target_link_libraries(linger_infer PRIVATE
      -Wl,--whole-archive ggml-base -Wl,--no-whole-archive
      llama mtmd)
  endif()
endif()
if(ANDROID)
  target_link_options(linger_infer PRIVATE -Wl,-z,max-page-size=16384)
endif()
set_target_properties(linger_infer PROPERTIES OUTPUT_NAME linger_infer SOVERSION 0 VERSION 0.3.0 BUILD_RPATH_USE_ORIGIN TRUE)

if(LINGER_BUILD_HEXAGON_PLUGIN)
  if(NOT LINGER_ENABLE_LLAMA)
    message(FATAL_ERROR "LINGER_BUILD_HEXAGON_PLUGIN requires LINGER_ENABLE_LLAMA=ON")
  endif()
  add_subdirectory(cmake/hexagon_plugin ${CMAKE_BINARY_DIR}/hexagon-plugin)
endif()

if(ANDROID)
  add_library(linger_infer_jni SHARED jni/linger_infer_jni.cpp)
  target_include_directories(linger_infer_jni PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(linger_infer_jni PRIVATE linger_infer log android)
  target_link_options(linger_infer_jni PRIVATE -Wl,-z,max-page-size=16384)
  set_target_properties(linger_infer_jni PROPERTIES OUTPUT_NAME linger_infer_jni)
endif()

add_executable(linger-infer-bench tools/linger-infer-bench.cpp)
target_link_libraries(linger-infer-bench PRIVATE linger_infer)
if(ANDROID OR UNIX)
  set_target_properties(linger-infer-bench PROPERTIES BUILD_RPATH "$ORIGIN:$ORIGIN/lib" INSTALL_RPATH "$ORIGIN:$ORIGIN/lib")
endif()
if(ANDROID)
  target_link_options(linger-infer-bench PRIVATE -Wl,-z,max-page-size=16384)
endif()

add_executable(linger-infer-pack-experts
  tools/linger-infer-pack-experts.cpp
  src/flash_moe/sha256.cpp
  src/flash_moe/gguf_reader.cpp
  src/flash_moe/expert_pack.cpp
)
target_include_directories(linger-infer-pack-experts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(ANDROID OR UNIX)
  set_target_properties(linger-infer-pack-experts PROPERTIES BUILD_RPATH "$ORIGIN:$ORIGIN/lib" INSTALL_RPATH "$ORIGIN:$ORIGIN/lib")
endif()
if(ANDROID)
  target_link_options(linger-infer-pack-experts PRIVATE -Wl,-z,max-page-size=16384)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_executable(linger_infer_tests tests/test_engine.cpp)
  target_include_directories(linger_infer_tests PRIVATE include src)
  if(LINGER_ENABLE_LLAMA)
    target_compile_definitions(linger_infer_tests PRIVATE LINGER_WITH_LLAMA=1)
    target_include_directories(linger_infer_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
  endif()
  target_link_libraries(linger_infer_tests PRIVATE linger_infer)
  add_test(NAME linger_infer_tests COMMAND linger_infer_tests)
  add_test(NAME verify_elf_16k_tests COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verify_elf.py)
  add_test(NAME bench_and_packer_cli_tests COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_and_scripts.py ${CMAKE_BINARY_DIR} ${LINGER_ENABLE_LLAMA})
endif()

install(TARGETS linger_infer linger-infer-bench linger-infer-pack-experts RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
