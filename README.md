# Distributed Matrix Multiplication Using Cannon's Algorithm (MPI, C)

A parallel implementation of square matrix multiplication ($C = A \times B$) across distributed-memory processes, using **Cannon's algorithm** and the **Message Passing Interface (MPI)**.

## Overview

* **Problem size:** two 100×100 matrices of random integers from 0 to 9 (fixed seed, stored as `double`).
* **Partitioning:** 2D block decomposition into 25×25 blocks on a 4×4 periodic Cartesian process grid (`MPI_Cart_create`).
* **Initial distribution:** Rank 0 sends each process its pre-skewed blocks of $A$ and $B$ (`MPI_Send` / `MPI_Recv`).
* **Compute and shift:** In each of 4 steps, every process multiplies its local blocks and adds to its part of $C$, then shifts $A$ left and $B$ up (`MPI_Sendrecv_replace`).
* **Collection:** Rank 0 receives the result blocks and assembles $C$.
* **Verification:** Rank 0 compares $C$ with a sequential multiplication, then prints the maximum absolute error and the top-left 5×5 of $A$, $B$ and $C$.

## Prerequisites

* A C compiler with C99 support (e.g., GCC)
* An MPI implementation (e.g., Open MPI or MPICH)

## Build and Run

```bash
# Compile
mpicc -O2 mpi_matrixmultiplication.c -o mpi_matmul -lm

# Run with 16 processes
mpirun -np 16 ./mpi_matmul
```

With Open MPI on a machine with fewer than 16 available slots, use:

```bash
mpirun --oversubscribe -np 16 ./mpi_matmul
```

## Configuration

`N` (matrix size) and `BLOCK` (block size) are compile-time constants in the source file.

* `N` must be divisible by `BLOCK`.
* The program must be run with exactly `(N / BLOCK)²` processes.
* The full matrices are allocated on the stack in every process, so a much larger `N` requires switching to heap allocation.
