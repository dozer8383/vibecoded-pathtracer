cmake_minimum_required(VERSION 3.24)
project(pathtracer LANGUAGES C CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(PT_CUDA_ARCH "89" CACHE STRING "GPU architecture (89 = Ada / RTX 40xx)")
set(CMAKE_CUDA_ARCHITECTURES ${PT_CUDA_ARCH})
set(OPTIX_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/external/optix/include" CACHE PATH "OptiX SDK headers")
option(PT_BUILD_PYTHON "Build the Python module" ON)
option(PT_BUILD_VIEWER "Build the GLFW interactive viewer" ON)

find_package(CUDAToolkit REQUIRED)

# ---- device code: OptiX-IR, embedded into the library ----------------------------------------
set(PT_DEVICE_DEPS
  ${CMAKE_SOURCE_DIR}/core/src/device/pathtrace.cu
  ${CMAKE_SOURCE_DIR}/core/src/device/bsdf.h
  ${CMAKE_SOURCE_DIR}/core/src/device/sampling.h
  ${CMAKE_SOURCE_DIR}/core/src/shared.h
  ${CMAKE_SOURCE_DIR}/core/src/vec.h)
set(PT_IR ${CMAKE_BINARY_DIR}/pathtrace.optixir)
add_custom_command(
  OUTPUT ${PT_IR}
  COMMAND ${CMAKE_CUDA_COMPILER} --optix-ir -arch=compute_${PT_CUDA_ARCH} -std=c++17 --use_fast_math -O3
          -I${OPTIX_INCLUDE_DIR} -I${CMAKE_SOURCE_DIR}/core/src
          ${CMAKE_SOURCE_DIR}/core/src/device/pathtrace.cu -o ${PT_IR}
  DEPENDS ${PT_DEVICE_DEPS}
  COMMENT "Compiling OptiX device programs")
add_custom_command(
  OUTPUT ${CMAKE_BINARY_DIR}/pathtrace_ir.c
  COMMAND ${CMAKE_COMMAND} -DIN=${PT_IR} -DOUT=${CMAKE_BINARY_DIR}/pathtrace_ir.c -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS ${PT_IR} ${CMAKE_SOURCE_DIR}/cmake/embed.cmake)

# ---- core renderer (shared library, no Python dependency) -------------------------------------
add_library(ptcore SHARED
  core/src/renderer.cpp
  core/src/loaders.cpp
  core/src/kernels.cu
  ${CMAKE_BINARY_DIR}/pathtrace_ir.c)
target_include_directories(ptcore PUBLIC core/include PRIVATE core/src ${OPTIX_INCLUDE_DIR})
target_link_libraries(ptcore PUBLIC CUDA::cudart_static PRIVATE ${CMAKE_DL_LIBS})
target_compile_options(ptcore PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wno-unused-function>)
set_target_properties(ptcore PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# ---- interactive viewer (optional) -------------------------------------------------------------
if(PT_BUILD_VIEWER)
  find_package(glfw3 QUIET)
  find_package(OpenGL QUIET)
  if(glfw3_FOUND AND OpenGL_FOUND)
    add_library(ptviewer SHARED viewer/viewer.cpp)
    target_include_directories(ptviewer PUBLIC viewer)
    target_link_libraries(ptviewer PUBLIC ptcore PRIVATE glfw OpenGL::GL CUDA::cudart_static)
    target_compile_options(ptviewer PRIVATE -O2 -Wall)
    set_target_properties(ptviewer PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
    add_executable(ptview viewer/main.cpp)
    target_link_libraries(ptview PRIVATE ptviewer ptcore)
    set_target_properties(ptview PROPERTIES BUILD_RPATH "$ORIGIN")
    set(PT_HAVE_VIEWER ON)
  else()
    message(STATUS "GLFW/OpenGL not found: viewer disabled")
  endif()
endif()

# ---- Python module -----------------------------------------------------------------------------
if(PT_BUILD_PYTHON)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_pathtracer NB_STATIC LTO python/src/bindings.cpp)
  target_link_libraries(_pathtracer PRIVATE ptcore)
  if(PT_HAVE_VIEWER)
    target_link_libraries(_pathtracer PRIVATE ptviewer)
    target_compile_definitions(_pathtracer PRIVATE PT_HAVE_VIEWER=1)
  endif()
  set(PT_PY_DIR ${CMAKE_SOURCE_DIR}/python/pathtracer)
  set_target_properties(_pathtracer PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${PT_PY_DIR} BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
  # place the shared libraries next to the extension so `import pathtracer` works from the source tree
  add_custom_command(TARGET _pathtracer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:ptcore> ${PT_PY_DIR}/)
  if(PT_HAVE_VIEWER)
    add_custom_command(TARGET _pathtracer POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:ptviewer> ${PT_PY_DIR}/)
  endif()
endif()
