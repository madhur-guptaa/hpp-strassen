# High-Performance Matrix Multiplication

This project implements and compares the performance of several matrix multiplication algorithms in C, leveraging OpenMP
for parallelism. It was developed as a coursework assignment for a High-Performance Programming course.

## Algorithms Implemented

1. **Standard Serial Multiplication**: The classic `O(n^3)` iterative algorithm.
2. **Strassen's Algorithm (Serial)**: A recursive algorithm with a lower theoretical complexity of `O(n^log2(7))`.
3. **Strassen's Algorithm (Parallel)**: A parallelized version of Strassen's algorithm using OpenMP tasks to accelerate
   the computation of the seven sub-problems.

## Dependencies

* A C compiler (GCC, Clang)
* [CMake](https://cmake.org/) (version 3.20 or higher)
* [OpenMP](https://www.openmp.org/)

On macOS, you can install OpenMP via Homebrew:

```bash
brew install libomp
```

## Build Instructions

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```

2. **Configure with CMake:**
   ```bash
   cmake -B cmake-build-debug -S .
   ```

3. **Build the project:**
   ```bash
   cmake --build cmake-build-debug
   ```
   This will create an executable named `High_Performance_Programming` inside the `cmake-build-debug` directory.

## How to Run

The program takes four arguments: the dimensions of the matrices (`n`, `m`, `p`) and the number of threads to use.

**Syntax:**

```bash
./cmake-build-debug/High_Performance_Programming <n> <m> <p> <threads>
```

**Example:**
To multiply a `512x512` matrix by a `512x512` matrix using 8 threads, run:

```bash
./cmake-build-debug/High_Performance_Programming 512 512 512 8
```

## Output

The program will:

1. Generate two random matrices (A: n x m, B: m x p) and save them to `input_matrices.txt`.
2. Run the three multiplication algorithms.
3. Verify that the results from the Strassen implementations are correct by comparing them against the standard
   algorithm's output.
4. Print the execution time for each algorithm to the console.
5. Append the timing results to `timings.txt` in the format: `algorithm_name n m p threads time_seconds`.
