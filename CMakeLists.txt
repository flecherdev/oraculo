cmake_minimum_required(VERSION 3.20)
project(oraculo VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- Options ---
option(ORACULO_BUILD_TESTS "Build tests" ON)
option(ORACULO_BUILD_EXAMPLES "Build example plugins" ON)
option(ORACULO_ENABLE_OPENMP "Enable OpenMP parallelization" OFF)
option(ORACULO_ENABLE_CUDA "Enable CUDA support" OFF)

# --- Sources ---
file(GLOB_RECURSE SOURCES src/*.cpp)
file(GLOB_RECURSE HEADERS include/*.hpp)
list(REMOVE_ITEM SOURCES ${CMAKE_SOURCE_DIR}/src/main.cpp)

# --- Platform detection ---
if(APPLE)
    set(PLATFORM_LIBS "-framework IOKit -framework CoreFoundation")
elseif(UNIX)
    set(PLATFORM_LIBS pthread ${CMAKE_DL_LIBS})
endif()

# --- Main Library ---
add_library(oraculo STATIC ${SOURCES} ${HEADERS})
target_include_directories(oraculo PUBLIC include)
target_link_libraries(oraculo PUBLIC ${PLATFORM_LIBS})

# --- Dependencies (after target exists) ---
include(cmake/Dependencies.cmake)

if(ORACULO_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(oraculo PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(oraculo PUBLIC ORACULO_OPENMP)
endif()

if(ORACULO_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        target_sources(oraculo PRIVATE src/core/CudaKernels.cu)
        target_link_libraries(oraculo PUBLIC CUDA::cuda_driver CUDA::cudart)
        target_compile_definitions(oraculo PUBLIC ORACULO_CUDA)
        # NVML for GPU monitoring
        find_library(NVML_LIBRARY nvidia-ml PATHS /usr/lib /usr/lib64 /usr/local/cuda/lib64)
        if(NVML_LIBRARY)
            target_link_libraries(oraculo PUBLIC ${NVML_LIBRARY})
            message(STATUS "NVML found: ${NVML_LIBRARY}")
        else()
            message(STATUS "NVML not found — GPU monitoring limited")
        endif()
        message(STATUS "CUDA support enabled (${CUDAToolkit_VERSION})")
    else()
        message(STATUS "CUDA toolkit not found — compiling without CUDA kernels")
    endif()
endif()

# --- Executable ---
add_executable(oraculo_cli src/main.cpp)
target_link_libraries(oraculo_cli PRIVATE oraculo)
target_compile_definitions(oraculo_cli PRIVATE PROJECT_VER="${PROJECT_VERSION}")

# --- Example Plugins ---
if(ORACULO_BUILD_EXAMPLES)
    add_subdirectory(examples/plugins/quant_plugin)
endif()

# --- Tests ---
if(ORACULO_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# --- Install ---
install(TARGETS oraculo oraculo_cli DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
