# Distributed Matrix Multiplication (C + MPI)

Computes C = A × B, where A is M×K, B is K×N and C is M×N.

## Architecture

The program uses **row-block data decomposition**. Every process runs the same binary. Rank 0 also acts as the root: it creates the data, collects the result and verifies it.

```
              Rank 0: creates A and B
                        |
        Scatterv rows of A, Bcast all of B
          +-------------+-------------+
          |             |             |
       Rank 0        Rank 1   ...  Rank P-1
     C0 = A0 x B   C1 = A1 x B     Cp = Ap x B
          |             |             |
          +-------------+-------------+
                        |
              Gatherv: rank 0 assembles C
```

## Steps

1. **Initialise.** Rank 0 fills A and B with integers from 0 to 9 (fixed seed 42).
2. **Partition.** Each process gets M / P rows of A. The first M % P processes get one extra row.
3. **Distribute.** `MPI_Scatterv` sends the rows of A. `MPI_Bcast` sends B, one row at a time.
4. **Compute.** Each process multiplies its block independently, with no communication.
5. **Collect.** `MPI_Gatherv` places the blocks of C on rank 0 in order.
6. **Verify.** Rank 0 repeats the multiplication serially and compares.

## Design choices

- Matrices are contiguous row-major arrays, so blocks of rows can be sent directly.
- The i-k-j loop order accesses memory sequentially, which uses the cache well.
- Row datatypes keep MPI element counts small.

## Cost

| Item | Cost |
|---|---|
| Computation per process | O(MKN / P) |
| Data moved | A and C once each; B copied to every process |
| Memory per worker | all of B (KN) plus its share of A and C |

## Limitations

- B is replicated on every process, which limits the largest problem size. Cannon's algorithm or SUMMA would avoid this.
- Rank 0 holds all the matrices and runs the serial check.
- The timing covers distribution, computation and collection, not initialisation or verification.

## Build and run

```
make
make run NP=4 N=1000
mpirun -np 4 ./matmul 301 200 150
make clean
```
