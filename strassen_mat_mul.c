#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <omp.h>
#include <time.h>

#define THRESHOLD 128
#define MAX_PARALLEL_DEPTH 3 // Adjust based on available threads (e.g., log2(threads))

// --- Function Prototypes ---
void generate_input_matrices(int n, int m, int p);

void load_input_matrices(int **A, int **B, int *n, int *m, int *p);

void free_matrix(int *matrix);

int *initialize_matrix(int n, int m);

void print_matrix(const int *matrix, int n, int m, int stride);

int minimum(int x, int y);

int maximum(int x, int y);

// Optimized Helper Functions (now accept stride/lda)
void matrix_multiplication_serial(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m, int p);

void matrix_addition(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m);

void matrix_subtraction(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m);

bool multiplication_check(const int *C, const int *result, const int n, const int p);

// Strassen Functions
void strassen_serial(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m, int p);

void strassen_parallel(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m, int p, int depth);

int main(int argc, char *argv[]) {
    if (argc != 5) {
        printf("Usage: %s <n> <m> <p> <threads> \n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int m = atoi(argv[2]);
    int p = atoi(argv[3]);
    int threads = atoi(argv[4]);

    if (n == 0 || m == 0 || p == 0) {
        printf("Invalid dimensions\n");
        return 0;
    }

    omp_set_num_threads(threads);
    srand(time(NULL));

    generate_input_matrices(n, m, p);

    int *A, *B;
    load_input_matrices(&A, &B, &n, &m, &p);

    // Note: Stride (lda) for a full matrix is equal to its column count
    printf("Matrix A (Top-left):\n");
    print_matrix(A, n, m, m);

    int *true_result = initialize_matrix(n, p);
    double start, end, time_taken;

    // 1. Serial Standard Multiplication
    printf("\nStarting Serial Standard Multiplication...\n");
    start = omp_get_wtime();
    matrix_multiplication_serial(A, m, B, p, true_result, p, n, m, p);
    end = omp_get_wtime();
    time_taken = end - start;

    FILE *timings = fopen("timings.txt", "a");
    if (timings) fprintf(timings, "serial_std %d %d %d 0 %f\n", n, m, p, time_taken);
    printf("Serial Standard Time: %f s\n", time_taken);

    // 2. Serial Strassen
    printf("\nStarting Serial Strassen...\n");
    int *C_serial = initialize_matrix(n, p);
    start = omp_get_wtime();
    strassen_serial(A, m, B, p, C_serial, p, n, m, p);
    end = omp_get_wtime();

    if (multiplication_check(C_serial, true_result, n, p)) {
        time_taken = end - start;
        if (timings) fprintf(timings, "serial_strassen %d %d %d 0 %f\n", n, m, p, time_taken);
        printf("Serial Strassen Time: %f s (Check Passed)\n", time_taken);
    } else {
        printf("Serial Strassen Check FAILED\n");
    }

    // 3. Parallel Strassen
    printf("\nStarting Parallel Strassen (Threads: %d)...\n", threads);
    int *C_parallel = initialize_matrix(n, p);
    start = omp_get_wtime();

#pragma omp parallel
    {
#pragma omp single
        {
            // Initial call with depth 0 and full strides
            strassen_parallel(A, m, B, p, C_parallel, p, n, m, p, 0);
        }
    }
    end = omp_get_wtime();

    if (multiplication_check(C_parallel, true_result, n, p)) {
        time_taken = end - start;
        if (timings) fprintf(timings, "parallel_strassen %d %d %d %d %f\n", n, m, p, threads, time_taken);
        printf("Parallel Strassen Time: %f s (Check Passed)\n", time_taken);
    } else {
        printf("Parallel Strassen Check FAILED\n");
    }

    if (timings) fclose(timings);
    free_matrix(A);
    free_matrix(B);
    free_matrix(true_result);
    free_matrix(C_serial);
    free_matrix(C_parallel);

    return 0;
}

// --- Matrix Management ---

int *initialize_matrix(const int n, const int m) {
    int *array = malloc(n * m * sizeof(int));
    if (array)
        memset(array, 0, n * m * sizeof(int));
    return array;
}

void free_matrix(int *matrix) {
    free(matrix);
}

void print_matrix(const int *matrix, const int n, const int m, int stride) {
    int display_n = minimum(n, 5);
    int display_m = minimum(m, 5);
    for (int i = 0; i < display_n; ++i) {
        for (int j = 0; j < display_m; ++j) {
            printf("%4d ", matrix[i * stride + j]);
        }
        printf("\n");
    }
}

// --- Helper Functions with Stride Support ---

void matrix_addition(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m) {
    // Parallelize addition if matrices are large enough
#pragma omp parallel for if (n * m > THRESHOLD * THRESHOLD)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            C[i * ldc + j] = A[i * lda + j] + B[i * ldb + j];
        }
    }
}

void matrix_subtraction(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m) {
#pragma omp parallel for if (n * m > THRESHOLD * THRESHOLD)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            C[i * ldc + j] = A[i * lda + j] - B[i * ldb + j];
        }
    }
}

void matrix_multiplication_serial(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m, int p) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < m; ++k) {
            int a_val = A[i * lda + k];
            for (int j = 0; j < p; ++j) {
                C[i * ldc + j] += a_val * B[k * ldb + j];
            }
        }
    }
}

// --- Core Logic ---

void strassen_serial(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m, int p) {
    // Base case: Use standard multiplication
    if (maximum(n, maximum(m, p)) <= THRESHOLD) {
        matrix_multiplication_serial(A, lda, B, ldb, C, ldc, n, m, p);
        return;
    }

    int n1 = (n + 1) / 2;
    int m1 = (m + 1) / 2;
    int p1 = (p + 1) / 2;

    // Pointers to submatrices (Using stride arithmetic, NO MALLOCS needed here)
    const int *A11 = A;
    const int *A12 = A + m1;
    const int *A21 = A + n1 * lda;
    const int *A22 = A + n1 * lda + m1;

    const int *B11 = B;
    const int *B12 = B + p1;
    const int *B21 = B + m1 * ldb;
    const int *B22 = B + m1 * ldb + p1;

    // Allocate temporary space for intermediate calculations
    // We still need mallocs for results of additions/subtractions
    int *T1 = initialize_matrix(n1, m1); // Temps for A parts
    int *T2 = initialize_matrix(m1, p1); // Temps for B parts

    // M1 to M7 result holders
    int *M1 = initialize_matrix(n1, p1);
    int *M2 = initialize_matrix(n1, p1);
    int *M3 = initialize_matrix(n1, p1);
    int *M4 = initialize_matrix(n1, p1);
    int *M5 = initialize_matrix(n1, p1);
    int *M6 = initialize_matrix(n1, p1);
    int *M7 = initialize_matrix(n1, p1);

    // M1 = (A11 + A22) * (B11 + B22)
    matrix_addition(A11, lda, A22, lda, T1, m1, n1, m1);
    matrix_addition(B11, ldb, B22, ldb, T2, p1, m1, p1);
    strassen_serial(T1, m1, T2, p1, M1, p1, n1, m1, p1);

    // M2 = (A21 + A22) * B11
    matrix_addition(A21, lda, A22, lda, T1, m1, n1, m1);
    strassen_serial(T1, m1, B11, ldb, M2, p1, n1, m1, p1);

    // M3 = A11 * (B12 - B22)
    matrix_subtraction(B12, ldb, B22, ldb, T2, p1, m1, p1);
    strassen_serial(A11, lda, T2, p1, M3, p1, n1, m1, p1);

    // M4 = A22 * (B21 - B11)
    matrix_subtraction(B21, ldb, B11, ldb, T2, p1, m1, p1);
    strassen_serial(A22, lda, T2, p1, M4, p1, n1, m1, p1);

    // M5 = (A11 + A12) * B22
    matrix_addition(A11, lda, A12, lda, T1, m1, n1, m1);
    strassen_serial(T1, m1, B22, ldb, M5, p1, n1, m1, p1);

    // M6 = (A21 - A11) * (B11 + B12)
    matrix_subtraction(A21, lda, A11, lda, T1, m1, n1, m1);
    matrix_addition(B11, ldb, B12, ldb, T2, p1, m1, p1);
    strassen_serial(T1, m1, T2, p1, M6, p1, n1, m1, p1);

    // M7 = (A12 - A22) * (B21 + B22)
    matrix_subtraction(A12, lda, A22, lda, T1, m1, n1, m1);
    matrix_addition(B21, ldb, B22, ldb, T2, p1, m1, p1);
    strassen_serial(T1, m1, T2, p1, M7, p1, n1, m1, p1);

    // Combine results into C
    // C11 = M1 + M4 - M5 + M7
    // C12 = M3 + M5
    // C21 = M2 + M4
    // C22 = M1 - M2 + M3 + M6
    for (int i = 0; i < n1; i++) {
        for (int j = 0; j < p1; j++) {
            int m1v = M1[i * p1 + j], m2v = M2[i * p1 + j], m3v = M3[i * p1 + j], m4v = M4[i * p1 + j];
            int m5v = M5[i * p1 + j], m6v = M6[i * p1 + j], m7v = M7[i * p1 + j];

            // C11
            C[i * ldc + j] = m1v + m4v - m5v + m7v;
            // C12
            if (j + p1 < p) C[i * ldc + (j + p1)] = m3v + m5v;
            // C21
            if (i + n1 < n) C[(i + n1) * ldc + j] = m2v + m4v;
            // C22
            if (i + n1 < n && j + p1 < p) C[(i + n1) * ldc + (j + p1)] = m1v - m2v + m3v + m6v;
        }
    }

    free_matrix(T1);
    free_matrix(T2);
    free_matrix(M1);
    free_matrix(M2);
    free_matrix(M3);
    free_matrix(M4);
    free_matrix(M5);
    free_matrix(M6);
    free_matrix(M7);
}

void strassen_parallel(const int *A, int lda, const int *B, int ldb, int *C, int ldc, int n, int m, int p, int depth) {
    // If threshold reached or recursion is too deep, switch to serial
    if (maximum(n, maximum(m, p)) <= THRESHOLD || depth > MAX_PARALLEL_DEPTH) {
        strassen_serial(A, lda, B, ldb, C, ldc, n, m, p);
        return;
    }

    int n1 = (n + 1) / 2;
    int m1 = (m + 1) / 2;
    int p1 = (p + 1) / 2;

    // Calculate sub-matrix pointers using strides (No malloc!)
    const int *A11 = A;
    const int *A12 = A + m1;
    const int *A21 = A + n1 * lda;
    const int *A22 = A + n1 * lda + m1;

    const int *B11 = B;
    const int *B12 = B + p1;
    const int *B21 = B + m1 * ldb;
    const int *B22 = B + m1 * ldb + p1;

    int *M1 = initialize_matrix(n1, p1);
    int *M2 = initialize_matrix(n1, p1);
    int *M3 = initialize_matrix(n1, p1);
    int *M4 = initialize_matrix(n1, p1);
    int *M5 = initialize_matrix(n1, p1);
    int *M6 = initialize_matrix(n1, p1);
    int *M7 = initialize_matrix(n1, p1);

    // Note: We allocate 'Temp' matrices inside the tasks to ensure thread safety
    // and because different tasks need their own working space.

    // Task 1: M1
#pragma omp task shared(M1) firstprivate(n1, m1, p1, depth)
    {
        int *T1 = initialize_matrix(n1, m1);
        int *T2 = initialize_matrix(m1, p1);
        matrix_addition(A11, lda, A22, lda, T1, m1, n1, m1);
        matrix_addition(B11, ldb, B22, ldb, T2, p1, m1, p1);
        strassen_parallel(T1, m1, T2, p1, M1, p1, n1, m1, p1, depth + 1);
        free_matrix(T1);
        free_matrix(T2);
    }

    // Task 2: M2
#pragma omp task shared(M2) firstprivate(n1, m1, p1, depth)
    {
        int *T1 = initialize_matrix(n1, m1);
        matrix_addition(A21, lda, A22, lda, T1, m1, n1, m1);
        strassen_parallel(T1, m1, B11, ldb, M2, p1, n1, m1, p1, depth + 1);
        free_matrix(T1);
    }

    // Task 3: M3
#pragma omp task shared(M3) firstprivate(n1, m1, p1, depth)
    {
        int *T2 = initialize_matrix(m1, p1);
        matrix_subtraction(B12, ldb, B22, ldb, T2, p1, m1, p1);
        strassen_parallel(A11, lda, T2, p1, M3, p1, n1, m1, p1, depth + 1);
        free_matrix(T2);
    }

    // Task 4: M4
#pragma omp task shared(M4) firstprivate(n1, m1, p1, depth)
    {
        int *T2 = initialize_matrix(m1, p1);
        matrix_subtraction(B21, ldb, B11, ldb, T2, p1, m1, p1);
        strassen_parallel(A22, lda, T2, p1, M4, p1, n1, m1, p1, depth + 1);
        free_matrix(T2);
    }

    // Task 5: M5
#pragma omp task shared(M5) firstprivate(n1, m1, p1, depth)
    {
        int *T1 = initialize_matrix(n1, m1);
        matrix_addition(A11, lda, A12, lda, T1, m1, n1, m1);
        strassen_parallel(T1, m1, B22, ldb, M5, p1, n1, m1, p1, depth + 1);
        free_matrix(T1);
    }

    // Task 6: M6
#pragma omp task shared(M6) firstprivate(n1, m1, p1, depth)
    {
        int *T1 = initialize_matrix(n1, m1);
        int *T2 = initialize_matrix(m1, p1);
        matrix_subtraction(A21, lda, A11, lda, T1, m1, n1, m1);
        matrix_addition(B11, ldb, B12, ldb, T2, p1, m1, p1);
        strassen_parallel(T1, m1, T2, p1, M6, p1, n1, m1, p1, depth + 1);
        free_matrix(T1);
        free_matrix(T2);
    }

    // Task 7: M7
#pragma omp task shared(M7) firstprivate(n1, m1, p1, depth)
    {
        int *T1 = initialize_matrix(n1, m1);
        int *T2 = initialize_matrix(m1, p1);
        matrix_subtraction(A12, lda, A22, lda, T1, m1, n1, m1);
        matrix_addition(B21, ldb, B22, ldb, T2, p1, m1, p1);
        strassen_parallel(T1, m1, T2, p1, M7, p1, n1, m1, p1, depth + 1);
        free_matrix(T1);
        free_matrix(T2);
    }

#pragma omp taskwait

    // Parallelize the combination step
    // This part runs on the thread that spawned the tasks, so we can use parallel for
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n1; i++) {
        for (int j = 0; j < p1; j++) {
            int m1v = M1[i * p1 + j], m2v = M2[i * p1 + j], m3v = M3[i * p1 + j], m4v = M4[i * p1 + j];
            int m5v = M5[i * p1 + j], m6v = M6[i * p1 + j], m7v = M7[i * p1 + j];

            C[i * ldc + j] = m1v + m4v - m5v + m7v;
            if (j + p1 < p) C[i * ldc + (j + p1)] = m3v + m5v;
            if (i + n1 < n) C[(i + n1) * ldc + j] = m2v + m4v;
            if (i + n1 < n && j + p1 < p) C[(i + n1) * ldc + (j + p1)] = m1v - m2v + m3v + m6v;
        }
    }

    free_matrix(M1);
    free_matrix(M2);
    free_matrix(M3);
    free_matrix(M4);
    free_matrix(M5);
    free_matrix(M6);
    free_matrix(M7);
}

// I/O Helper implementations (condensed)
void generate_input_matrices(int n, int m, int p) {
    FILE *file = fopen("input_matrices.txt", "w");
    if (!file) return;
    fprintf(file, "%d %d %d\n", n, m, p);
    for (int i = 0; i < n * m; i++) fprintf(file, "%d ", rand() % 199 - 99);
    fprintf(file, "\n");
    for (int i = 0; i < m * p; i++) fprintf(file, "%d ", rand() % 199 - 99);
    fclose(file);
}

void load_input_matrices(int **A, int **B, int *n, int *m, int *p) {
    FILE *file = fopen("input_matrices.txt", "r");
    if (!file) return;
    fscanf(file, "%d %d %d", n, m, p);
    *A = initialize_matrix(*n, *m);
    *B = initialize_matrix(*m, *p);
    for (int i = 0; i < (*n) * (*m); i++) fscanf(file, "%d", &(*A)[i]);
    for (int i = 0; i < (*m) * (*p); i++) fscanf(file, "%d", &(*B)[i]);
    fclose(file);
}

int minimum(int x, int y) { return x < y ? x : y; }
int maximum(int x, int y) { return x > y ? x : y; }
bool multiplication_check(const int *C, const int *result, const int n, const int p) {
    bool check = true;
    for (int i = 0; i < n * p; ++i) if (C[i] != result[i]) check = false;
    return check;
}
