cmake_minimum_required(VERSION 3.20)
project(High_Performance_Programming C)

set(CMAKE_C_STANDARD 17)

# --- MAC OS OPENMP SETUP ---
if (APPLE)
    if (EXISTS "/opt/homebrew/opt/libomp")
        set(OpenMP_ROOT "/opt/homebrew/opt/libomp")
    elseif (EXISTS "/usr/local/opt/libomp")
        set(OpenMP_ROOT "/usr/local/opt/libomp")
    endif ()
    include_directories(${OpenMP_ROOT}/include)
    link_directories(${OpenMP_ROOT}/lib)
endif ()

find_package(OpenMP REQUIRED)

# --- ERROR FIX IS HERE ---
# Only ONE add_executable command is allowed for the target "High_Performance_Programming".
# Since strassen_mat_mul.c contains your main() function, we list only that.
add_executable(High_Performance_Programming strassen_mat_mul.c)
#add_executable(High_Performance_Programming main.c)

# --- LINKING & FLAGS ---
if (OpenMP_C_FOUND)
    target_link_libraries(High_Performance_Programming PRIVATE OpenMP::OpenMP_C)
else ()
    target_link_libraries(High_Performance_Programming PRIVATE "-Xpreprocessor -fopenmp -lomp")
endif ()

if (CMAKE_COMPILER_IS_GNUCC OR CMAKE_C_COMPILER_ID MATCHES "Clang")
    # -O3 is critical for performance grading
    target_compile_options(High_Performance_Programming PRIVATE -O3 -march=native -Wall)

    if (APPLE)
        target_compile_options(High_Performance_Programming PRIVATE -Xpreprocessor -fopenmp)
    endif ()
endif ()