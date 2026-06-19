# oraculo Dependencies
# This file manages optional third-party dependencies.
# Must be included AFTER add_library(oraculo ...)

# --- yaml-cpp (for config parsing) ---
find_package(yaml-cpp QUIET)
if(NOT yaml-cpp_FOUND)
    message(STATUS "yaml-cpp not found — using bundled config parser")
else()
    message(STATUS "yaml-cpp found")
    target_link_libraries(oraculo PUBLIC yaml-cpp)
    target_compile_definitions(oraculo PUBLIC ORACULO_HAS_YAML)
endif()

# --- nlohmann_json (for JSON config) ---
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "nlohmann_json not found — using bundled JSON parser")
else()
    message(STATUS "nlohmann_json found")
    target_link_libraries(oraculo PUBLIC nlohmann_json::nlohmann_json)
    target_compile_definitions(oraculo PUBLIC ORACULO_HAS_JSON)
endif()

# --- llama.cpp (optional inference backend) ---
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LLAMA QUIET llama)
endif()

if(LLAMA_FOUND)
    message(STATUS "llama.cpp found: ${LLAMA_LIBRARIES}")
    target_include_directories(oraculo PUBLIC ${LLAMA_INCLUDE_DIRS} /opt/homebrew/include)
    target_link_libraries(oraculo PUBLIC ${LLAMA_LINK_LIBRARIES})
    # Find and link mtmd (multimodal projector support)
    find_library(MTMD_LIBRARY mtmd PATHS ${LLAMA_LIBDIR} /opt/homebrew/lib NO_DEFAULT_PATH)
    if(MTMD_LIBRARY)
        target_link_libraries(oraculo PUBLIC ${MTMD_LIBRARY})
        message(STATUS "mtmd found: ${MTMD_LIBRARY}")
    else()
        message(STATUS "mtmd not found — vision model support disabled")
    endif()
    target_compile_definitions(oraculo PUBLIC ORACULO_LLAMA)
    target_sources(oraculo PRIVATE ${CMAKE_SOURCE_DIR}/src/core/LlamaBackend.cpp)
else()
    message(STATUS "llama.cpp not found — using CPU-only backend (no inference)")
endif()

# --- Google Test (for unit tests) ---
if(ORACULO_BUILD_TESTS)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "GTest not found — will use FetchContent")
        include(FetchContent)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
        )
        FetchContent_MakeAvailable(googletest)
    endif()
endif()
