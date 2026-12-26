# CV84X6 Full-Stack EVB-Free Simulator & CUDA Acceleration Backend (Opt-in: -DCV84X6_BUILD_SIM=ON)
# SPDX-License-Identifier: Apache-2.0

set(CV84X6_SIM_CUDA_ARCH "sm_75" CACHE STRING "Target SM architecture for embedded simulator CUDA PTX")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(CUDAToolkit QUIET)
find_program(CV84X6_SIM_NVCC_EXE nvcc)
find_program(CV84X6_SIM_CLANG_EXE clang++)

set(SIM_PTX_HEADER "${CMAKE_CURRENT_BINARY_DIR}/sim_kernels_ptx.hpp")
set(SIM_PTX_FILE "${CMAKE_CURRENT_BINARY_DIR}/sim_kernels.ptx")
set(SIM_HAS_PTX OFF)

if(CUDAToolkit_FOUND AND CV84X6_SIM_NVCC_EXE)
    message(STATUS "[cv84x6-sim] Using native nvcc (${CV84X6_SIM_NVCC_EXE}) for CUDA PTX (${CV84X6_SIM_CUDA_ARCH})")
    add_custom_command(
        OUTPUT "${SIM_PTX_FILE}"
        COMMAND "${CV84X6_SIM_NVCC_EXE}" -ptx -O3 -arch=${CV84X6_SIM_CUDA_ARCH}
                "${CMAKE_CURRENT_SOURCE_DIR}/cuda/sim_kernels.cu"
                -o "${SIM_PTX_FILE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/sim_kernels.cu"
        COMMENT "Compiling CV84X6 simulator CUDA kernels via nvcc (${CV84X6_SIM_CUDA_ARCH})"
        VERBATIM
    )
    set(SIM_HAS_PTX ON)
elseif(CV84X6_SIM_CLANG_EXE)
    # Probe the compiler independently. A syntax error in a real kernel
    # must fail the build instead of silently disabling CUDA.
    set(_sim_probe "${CMAKE_CURRENT_BINARY_DIR}/_probe_sim_kernels.cu")
    file(WRITE "${_sim_probe}" "__attribute__((global)) void probe() {}\n")
    execute_process(
        COMMAND "${CV84X6_SIM_CLANG_EXE}" -S -O2 --cuda-gpu-arch=${CV84X6_SIM_CUDA_ARCH}
                -x cuda --cuda-device-only -nocudalib -nocudainc
                "${_sim_probe}" -o "${CMAKE_CURRENT_BINARY_DIR}/_probe_sim_kernels.ptx"
        RESULT_VARIABLE _clang_ptx_rc
        OUTPUT_QUIET ERROR_QUIET
    )
    file(REMOVE "${_sim_probe}" "${CMAKE_CURRENT_BINARY_DIR}/_probe_sim_kernels.ptx")
    if(_clang_ptx_rc EQUAL 0)
        message(STATUS "[cv84x6-sim] Using clang nvptx64 (${CV84X6_SIM_CLANG_EXE}) for zero-SDK CUDA PTX (${CV84X6_SIM_CUDA_ARCH})")
        add_custom_command(
            OUTPUT "${SIM_PTX_FILE}"
            COMMAND "${CV84X6_SIM_CLANG_EXE}" -S -O3 --cuda-gpu-arch=${CV84X6_SIM_CUDA_ARCH}
                    -x cuda --cuda-device-only -nocudalib -nocudainc
                    "${CMAKE_CURRENT_SOURCE_DIR}/cuda/sim_kernels.cu"
                    -o "${SIM_PTX_FILE}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/sim_kernels.cu"
            COMMENT "Compiling CV84X6 simulator CUDA kernels via clang nvptx64 (${CV84X6_SIM_CUDA_ARCH})"
            VERBATIM
        )
        set(SIM_HAS_PTX ON)
    else()
        message(STATUS "[cv84x6-sim] clang++ lacks nvptx64 backend; building simulator with CPU-only backend")
    endif()
else()
    message(STATUS "[cv84x6-sim] Neither nvcc nor clang++ found; building simulator with CPU-only backend")
endif()

if(SIM_HAS_PTX)
    add_custom_command(
        OUTPUT "${SIM_PTX_HEADER}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda/embed_ptx.py"
                "${SIM_PTX_FILE}" "${SIM_PTX_HEADER}"
        DEPENDS "${SIM_PTX_FILE}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda/embed_ptx.py"
        COMMENT "Embedding compiled CUDA PTX into sim_kernels_ptx.hpp"
        VERBATIM
    )
    add_custom_target(cv84x6_sim_ptx_gen DEPENDS "${SIM_PTX_HEADER}")
endif()

# Core simulator library (topology, virtual ION pool, ISA decoder, CUDA driver backend, timing, executor)
add_library(cv84x6_sim_core STATIC
    sim_topology.cpp
    sim_memory.cpp
    sim_isa_decode.cpp
    sim_timing.cpp
    sim_executor.cpp
    cuda/sim_cuda_backend.cpp
)
target_include_directories(cv84x6_sim_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(cv84x6_sim_core PUBLIC
    cv84x6_core
    pthread
    ${CMAKE_DL_LIBS}
)
target_compile_options(cv84x6_sim_core PRIVATE -Wall -Wextra -Wpedantic)
if(SIM_HAS_PTX)
    add_dependencies(cv84x6_sim_core cv84x6_sim_ptx_gen)
    target_compile_definitions(cv84x6_sim_core PRIVATE CV84X6_SIM_HAS_PTX=1)
endif()

# Drop-in virtual libbmlib.so.0 shared library: libcv84x6_sim_bmlib.so
# Sets SONAME=libbmlib.so.0 so LD_PRELOAD satisfies both DT_NEEDED libbmlib.so.0
# and dlopen("libbmlib.so.0", RTLD_NOLOAD) inside src/runtime.cpp!
add_library(cv84x6_sim_bmlib SHARED
    sim_bmlib_c_api.cpp
)
set_target_properties(cv84x6_sim_bmlib PROPERTIES
    OUTPUT_NAME "cv84x6_sim_bmlib"
    NO_SONAME ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(cv84x6_sim_bmlib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/packaging/ci_bmlib_stub/include
)
target_link_libraries(cv84x6_sim_bmlib PRIVATE cv84x6_sim_core)
target_compile_options(cv84x6_sim_bmlib PRIVATE -Wall -Wextra -Wpedantic)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(cv84x6_sim_bmlib PRIVATE "LINKER:-soname,libbmlib.so.0")
endif()

# Create drop-in libbmlib.so.0 / libbmlib.so symlinks in sim build dir for LD_LIBRARY_PATH usage
add_custom_command(TARGET cv84x6_sim_bmlib POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink "$<TARGET_FILE_NAME:cv84x6_sim_bmlib>"
            "${CMAKE_CURRENT_BINARY_DIR}/libbmlib.so.0"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "libbmlib.so.0"
            "${CMAKE_CURRENT_BINARY_DIR}/libbmlib.so"
)

# CLI report viewer / formatter: cv84x6-sim-report
add_executable(cv84x6-sim-report tools/cv84x6_sim_report.cpp)
target_link_libraries(cv84x6-sim-report PRIVATE cv84x6_sim_core)
target_compile_options(cv84x6-sim-report PRIVATE -Wall -Wextra -Wpedantic)

if(CV84X6_BUILD_TESTS)
    add_test(NAME test_sim_selftest COMMAND bash
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sim_selftest.sh"
        "${CMAKE_SOURCE_DIR}/tools/run_sim_selftest.sh")

    add_executable(test_sim_topologies tests/test_sim_topologies.cpp)
    target_include_directories(test_sim_topologies PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/packaging/ci_bmlib_stub/include
        ${CMAKE_SOURCE_DIR}/tests
    )
    target_link_libraries(test_sim_topologies PRIVATE cv84x6_sim_bmlib cv84x6_sim_core)
    set_target_properties(test_sim_topologies PROPERTIES
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_compile_options(test_sim_topologies PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_sim_topologies COMMAND test_sim_topologies)

    add_executable(test_sim_cuda_parity tests/test_sim_cuda_parity.cpp)
    target_include_directories(test_sim_cuda_parity PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests
    )
    target_link_libraries(test_sim_cuda_parity PRIVATE cv84x6_sim_core)
    target_compile_options(test_sim_cuda_parity PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_sim_cuda_parity COMMAND test_sim_cuda_parity)

    add_executable(test_sim_isa tests/test_sim_isa.cpp)
    target_include_directories(test_sim_isa PRIVATE ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(test_sim_isa PRIVATE cv84x6_sim_core)
    target_compile_options(test_sim_isa PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_sim_isa COMMAND test_sim_isa)

    add_executable(test_sim_timing tests/test_sim_timing.cpp)
    target_include_directories(test_sim_timing PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests
    )
    target_link_libraries(test_sim_timing PRIVATE cv84x6_sim_core)
    target_compile_options(test_sim_timing PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_sim_timing COMMAND test_sim_timing)

    add_executable(test_sim_e2e_bmlib
        tests/test_sim_e2e_bmlib.cpp
        ${CMAKE_SOURCE_DIR}/src/runtime.cpp
    )
    target_compile_definitions(test_sim_e2e_bmlib PRIVATE CV84X6_ENABLE_BMLIB)
    target_include_directories(test_sim_e2e_bmlib PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/packaging/ci_bmlib_stub/include
        ${CMAKE_SOURCE_DIR}/tests
    )
    target_link_libraries(test_sim_e2e_bmlib PRIVATE cv84x6_sim_bmlib cv84x6_sim_core)
    set_target_properties(test_sim_e2e_bmlib PROPERTIES
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_compile_options(test_sim_e2e_bmlib PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_sim_e2e_bmlib cv84x6-sim-report)
    add_test(NAME test_sim_e2e_bmlib COMMAND test_sim_e2e_bmlib "$<TARGET_FILE:cv84x6-sim-report>")
endif()
