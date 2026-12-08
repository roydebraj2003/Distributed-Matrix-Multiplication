/*
 * Distributed matrix multiplication C = A * B using MPI (row-block).
 *
 * Build: mpicc -O2 -Wall -o matmul matmul_mpi.c -lm
 * Run:   mpirun -np 4 ./matmul M K N      (A is MxK, B is KxN)
 */
#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double *alloc_matrix(int rows, int cols)
{
    size_t n = (size_t)rows * cols;
    double *m = malloc((n ? n : 1) * sizeof *m);
    if (!m) {
        fprintf(stderr, "Out of memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return m;
}

/* C = A * B. The i-k-j order walks memory contiguously (cache friendly). */
static void multiply(const double *A, const double *B, double *C,
                     int m, int k, int n)
{
    for (int i = 0; i < m; i++) {
        double *c = C + (size_t)i * n;
        for (int j = 0; j < n; j++)
            c[j] = 0.0;
        for (int p = 0; p < k; p++) {
            double a = A[(size_t)i * k + p];
            const double *b = B + (size_t)p * n;
            for (int j = 0; j < n; j++)
                c[j] += a * b[j];
        }
    }
}

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int M = argc > 1 ? atoi(argv[1]) : 512;
    int K = argc > 2 ? atoi(argv[2]) : M;
    int N = argc > 3 ? atoi(argv[3]) : M;
    if (M <= 0 || K <= 0 || N <= 0) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s [M [K [N]]] (positive integers)\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    double *A = NULL, *C = NULL;
    double *B = alloc_matrix(K, N);   /* every process needs all of B */

    if (rank == 0) {
        A = alloc_matrix(M, K);
        C = alloc_matrix(M, N);
        srand(42);
        for (size_t i = 0; i < (size_t)M * K; i++) A[i] = rand() % 10;
        for (size_t i = 0; i < (size_t)K * N; i++) B[i] = rand() % 10;
    }

    /* Whole-row datatypes keep MPI's int counts small. */
    MPI_Datatype rowA, rowC;
    MPI_Type_contiguous(K, MPI_DOUBLE, &rowA);
    MPI_Type_contiguous(N, MPI_DOUBLE, &rowC);
    MPI_Type_commit(&rowA);
    MPI_Type_commit(&rowC);

    /* Share the rows as evenly as possible; the first M % size get one extra. */
    int *counts = malloc(size * sizeof *counts);
    int *displs = malloc(size * sizeof *displs);
    if (!counts || !displs)
        MPI_Abort(MPI_COMM_WORLD, 1);
    for (int p = 0, offset = 0; p < size; p++) {
        counts[p] = M / size + (p < M % size);
        displs[p] = offset;
        offset += counts[p];
    }
    int rows = counts[rank];
    double *localA = alloc_matrix(rows, K);
    double *localC = alloc_matrix(rows, N);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    MPI_Scatterv(A, counts, displs, rowA, localA, rows, rowA, 0, MPI_COMM_WORLD);
    for (int p = 0; p < K; p++)
        MPI_Bcast(B + (size_t)p * N, 1, rowC, 0, MPI_COMM_WORLD);
    multiply(localA, B, localC, rows, K, N);
    MPI_Gatherv(localC, rows, rowC, C, counts, displs, rowC, 0, MPI_COMM_WORLD);

    double elapsed = MPI_Wtime() - start;

    if (rank == 0) {
        printf("%dx%d * %dx%d on %d processes: %.4f s\n",
               M, K, K, N, size, elapsed);

        /* Verify against a serial multiplication. */
        double *ref = alloc_matrix(M, N);
        multiply(A, B, ref, M, K, N);
        size_t bad = 0;
        for (size_t i = 0; i < (size_t)M * N; i++)
            if (fabs(ref[i] - C[i]) > 1e-9) bad++;
        printf("Verification: %s\n", bad ? "FAILED" : "PASSED");
        free(ref);
    }

    MPI_Type_free(&rowA);
    MPI_Type_free(&rowC);
    free(A); free(B); free(C);
    free(localA); free(localC);
    free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
