# SPDX-License-Identifier: CC0-1.0
#
# ISO C99 CMake build and CTest harness for libsafepqc and all 14 test suites.

cmake_minimum_required(VERSION 3.16)
project(safe_pqc VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(SAFE_PQC_SCHEMES
    falcon
    sqisign
    mayo
    uov
    qruov
    snova
    sdith
    mqom
    faest
    bike
    mceliece
    mldsa
    sntrup761
)

set(SAFE_PQC_SRCS
    common/safe_ctdiv.c
    common/safe_posit.c
    common/safe_zeroize.c
)
foreach(scheme IN LISTS SAFE_PQC_SCHEMES)
    list(APPEND SAFE_PQC_SRCS "${scheme}/safe_${scheme}.c")
endforeach()

add_library(safepqc STATIC ${SAFE_PQC_SRCS})
set_target_properties(safepqc PROPERTIES
    OUTPUT_NAME safepqc
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
)
target_include_directories(safepqc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

set(SAFE_PQC_WARN_FLAGS "")
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCCompilerFlag)
    list(APPEND SAFE_PQC_WARN_FLAGS
        -Wpedantic -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow -Wvla
        -Wstrict-prototypes -Wmissing-prototypes -Wold-style-definition
        -Wcast-qual -Wcast-align -Wundef -Wformat=2
        -fstrict-aliasing -Werror
    )
    check_c_compiler_flag("-Wstrict-aliasing=2" SAFE_PQC_HAS_STRICT_ALIASING_2)
    if(SAFE_PQC_HAS_STRICT_ALIASING_2)
        list(APPEND SAFE_PQC_WARN_FLAGS "-Wstrict-aliasing=2")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
        check_c_compiler_flag("-fcf-protection=full" SAFE_PQC_HAS_CF_PROTECTION)
        if(SAFE_PQC_HAS_CF_PROTECTION)
            list(APPEND SAFE_PQC_WARN_FLAGS "-fcf-protection=full")
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
        check_c_compiler_flag("-mbranch-protection=standard" SAFE_PQC_HAS_BRANCH_PROTECTION)
        if(SAFE_PQC_HAS_BRANCH_PROTECTION)
            list(APPEND SAFE_PQC_WARN_FLAGS "-mbranch-protection=standard")
        endif()
    endif()
    target_compile_options(safepqc PRIVATE ${SAFE_PQC_WARN_FLAGS})
elseif(MSVC)
    target_compile_options(safepqc PRIVATE /W4)
endif()

enable_testing()

add_executable(test_common tests/test_common.c)
target_link_libraries(test_common PRIVATE safepqc)
if(SAFE_PQC_WARN_FLAGS)
    target_compile_options(test_common PRIVATE ${SAFE_PQC_WARN_FLAGS})
endif()
add_test(NAME test_common COMMAND test_common)

foreach(scheme IN LISTS SAFE_PQC_SCHEMES)
    add_executable("test_${scheme}" "${scheme}/test_${scheme}.c")
    target_link_libraries("test_${scheme}" PRIVATE safepqc)
    if(SAFE_PQC_WARN_FLAGS)
        target_compile_options("test_${scheme}" PRIVATE ${SAFE_PQC_WARN_FLAGS})
    endif()
    add_test(NAME "test_${scheme}" COMMAND "test_${scheme}")
endforeach()
