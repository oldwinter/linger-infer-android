# Clean-room MIT build of upstream ggml-org/llama.cpp `ggml-hexagon` as a
# dynamically loadable Android ARM64 plugin (`libggml-hexagon.so`, 16 KiB ELF
# aligned, linked against `linger_infer`'s single `ggml-base` instance) plus
# the five QDSP6 Hexagon HTP DSP skels (`v73`, `v75`, `v79`, `v81`, `v85`)
# installed strictly into a separate `htp/` directory.

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(LLAMA_ROOT "${CMAKE_SOURCE_DIR}/third_party/llama.cpp")
set(HEXAGON_SRC_DIR "${LLAMA_ROOT}/ggml/src/ggml-hexagon")
set(HEXAGON_HTP_OUT_DIR "${CMAKE_BINARY_DIR}/htp" CACHE PATH "Output directory for QDSP6 HTP DSP skels")

if(NOT HEXAGON_SDK_ROOT)
  set(HEXAGON_SDK_ROOT "$ENV{HEXAGON_SDK_ROOT}")
endif()
if(NOT HEXAGON_TOOLS_ROOT)
  set(HEXAGON_TOOLS_ROOT "$ENV{HEXAGON_TOOLS_ROOT}")
endif()

set(_hex_validate_args validate "--sdk-root=${HEXAGON_SDK_ROOT}" "--tools-root=${HEXAGON_TOOLS_ROOT}")
if(ANDROID)
  if(CMAKE_ANDROID_NDK)
    set(_linger_ndk_root "${CMAKE_ANDROID_NDK}")
  elseif(DEFINED ENV{ANDROID_NDK_ROOT})
    set(_linger_ndk_root "$ENV{ANDROID_NDK_ROOT}")
  elseif(DEFINED ENV{ANDROID_NDK_HOME})
    set(_linger_ndk_root "$ENV{ANDROID_NDK_HOME}")
  endif()
  list(APPEND _hex_validate_args --target android "--ndk-root=${_linger_ndk_root}")
else()
  list(APPEND _hex_validate_args --target linux)
endif()

execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${HEXAGON_SRC_DIR}/toolchain.py" ${_hex_validate_args}
  RESULT_VARIABLE _hex_status
  OUTPUT_VARIABLE _hex_paths
  ERROR_VARIABLE _hex_error
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _hex_status EQUAL 0)
  message(FATAL_ERROR "Hexagon toolchain validation failed: ${_hex_error}")
endif()

string(JSON HEXAGON_SDK_ROOT GET "${_hex_paths}" HEXAGON_SDK_ROOT)
string(JSON HEXAGON_TOOLS_ROOT GET "${_hex_paths}" HEXAGON_TOOLS_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_SDK_ROOT}" HEXAGON_SDK_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)
message(STATUS "linger-hexagon: validated SDK=${HEXAGON_SDK_ROOT} TOOLS=${HEXAGON_TOOLS_ROOT}")

if(NOT PREBUILT_LIB_DIR)
  if(ANDROID)
    set(PREBUILT_LIB_DIR "android_aarch64")
  else()
    set(PREBUILT_LIB_DIR "linux_aarch64")
  endif()
endif()

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include(ExternalProject)

option(GGML_HEXAGON_HTP_DEBUG "Enable HTP DSP debug output" OFF)
set(GGML_HEXAGON_HTP_BUILD_TYPE "Release" CACHE STRING "HTP DSP skel build type")

add_library(linger_htp_iface OBJECT
  ${CMAKE_CURRENT_BINARY_DIR}/htp_iface_stub.c)
set_target_properties(linger_htp_iface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(linger_htp_iface PUBLIC
  ${HEXAGON_SDK_ROOT}/incs
  ${HEXAGON_SDK_ROOT}/utils/examples
  ${HEXAGON_SRC_DIR}/htp
  ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(linger_htp_iface PRIVATE
  ${HEXAGON_SDK_ROOT}/incs/stddef)

build_idl(${HEXAGON_SRC_DIR}/htp/htp_iface.idl linger_htp_iface)

set(HEXAGON_HOST_SOURCES
  ${HEXAGON_SRC_DIR}/ggml-hexagon.cpp
  ${HEXAGON_SRC_DIR}/htp-kparams.cpp
  ${HEXAGON_SRC_DIR}/htp-opnode.cpp
  ${HEXAGON_SRC_DIR}/htp-fusion.cpp
  ${HEXAGON_SRC_DIR}/htp-lower.cpp
  ${HEXAGON_SRC_DIR}/htp-repack.cpp
  ${HEXAGON_SRC_DIR}/htp-drv.cpp)

add_library(ggml-hexagon SHARED ${HEXAGON_HOST_SOURCES})
target_compile_features(ggml-hexagon PRIVATE c_std_11 cxx_std_17)
target_compile_definitions(ggml-hexagon PRIVATE
  GGML_BACKEND_DL
  GGML_BACKEND_SHARED
  GGML_BACKEND_BUILD
  _GNU_SOURCE)
target_include_directories(ggml-hexagon PRIVATE
  ${HEXAGON_SRC_DIR}
  ${HEXAGON_SRC_DIR}/htp
  ${CMAKE_CURRENT_BINARY_DIR}
  ${LLAMA_ROOT}/ggml/include
  ${LLAMA_ROOT}/ggml/src)
target_include_directories(ggml-hexagon SYSTEM PRIVATE
  ${HEXAGON_SDK_ROOT}/incs
  ${HEXAGON_SDK_ROOT}/incs/stddef
  ${HEXAGON_SDK_ROOT}/utils/examples)

# Link against linger_infer (which exports the single process-wide ggml-base
# C API) so multi-buffer identity and logging stay unified with zero duplicate
# ggml-base instances and zero extra companion .so dependencies.
target_link_libraries(ggml-hexagon PRIVATE linger_infer linger_htp_iface dl)
if(ANDROID)
  target_link_libraries(ggml-hexagon PRIVATE log)
  target_link_options(ggml-hexagon PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,--exclude-libs,ALL)
endif()
set_target_properties(ggml-hexagon PROPERTIES
  OUTPUT_NAME ggml-hexagon
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN")

file(MAKE_DIRECTORY "${HEXAGON_HTP_OUT_DIR}")

set(LINGER_HTP_SKEL_TARGETS)
function(linger_build_htp_skel V)
  ExternalProject_Add(linger-htp-${V}
    SOURCE_DIR "${HEXAGON_SRC_DIR}/htp"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/htp-${V}-build"
    BUILD_ALWAYS ON
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=${GGML_HEXAGON_HTP_BUILD_TYPE}
      -DCMAKE_TOOLCHAIN_FILE=${HEXAGON_SRC_DIR}/htp/cmake-toolchain.cmake
      -DCMAKE_INSTALL_LIBDIR=${HEXAGON_HTP_OUT_DIR}
      -DHEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT}
      -DHEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT}
      -DHEXAGON_HTP_DEBUG=${GGML_HEXAGON_HTP_DEBUG}
      -DDSP_VERSION=${V}
      -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
      -DPREBUILT_LIB_DIR=toolv21_${V})
  list(APPEND LINGER_HTP_SKEL_TARGETS linger-htp-${V})
  set(LINGER_HTP_SKEL_TARGETS "${LINGER_HTP_SKEL_TARGETS}" PARENT_SCOPE)
endfunction()

linger_build_htp_skel(v73)
linger_build_htp_skel(v75)
linger_build_htp_skel(v79)
linger_build_htp_skel(v81)
linger_build_htp_skel(v85)

add_custom_target(linger_hexagon_skels ALL DEPENDS ${LINGER_HTP_SKEL_TARGETS})
add_dependencies(ggml-hexagon linger_hexagon_skels)
