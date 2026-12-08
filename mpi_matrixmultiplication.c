#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define N 100
#define BLOCK 25
#define GRID_DIM (N / BLOCK) 


void block_matmul_add(double A[BLOCK][BLOCK], double B[BLOCK][BLOCK], double C[BLOCK][BLOCK]) {
    for (int i = 0; i < BLOCK; i++) {
        for (int j = 0; j < BLOCK; j++) {
            double sum = 0.0;
            for (int k = 0; k < BLOCK; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] += sum;
        }
    }
}

void sequential_matmul(double A[N][N], double B[N][N], double C_ref[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) {
                sum += A[i][k] * B[k][j];
            }
            C_ref[i][j] = sum;
        }
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != GRID_DIM * GRID_DIM) {
        if (rank == 0) fprintf(stderr, "Run with %d processes.\n", GRID_DIM * GRID_DIM);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    
    int dims[2] = {GRID_DIM, GRID_DIM};
    int periods[2] = {1, 1};
    int coords[2];
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);
    MPI_Comm_rank(cart_comm, &rank);
    MPI_Cart_coords(cart_comm, rank, 2, coords);

    double A[N][N], B[N][N], C[N][N], C_ref[N][N];
    double local_A[BLOCK][BLOCK];           
    double local_B[BLOCK][BLOCK];           
    double local_C[BLOCK][BLOCK] = {{0.0}}; 

    if (rank == 0) {
        srand(42);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                A[i][j] = (double)(rand() % 10);
                B[i][j] = (double)(rand() % 10);
            }
        }
    }

    
    if (rank == 0) {
        for (int p = 0; p < size; p++) {
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            int r = p_coords[0];
            int c = p_coords[1];

            int a_col_block = (c + r) % GRID_DIM; 
            int b_row_block = (r + c) % GRID_DIM; 

            double send_A[BLOCK][BLOCK], send_B[BLOCK][BLOCK];
            for (int i = 0; i < BLOCK; i++) {
                for (int j = 0; j < BLOCK; j++) {
                    send_A[i][j] = A[r * BLOCK + i][a_col_block * BLOCK + j];
                    send_B[i][j] = B[b_row_block * BLOCK + i][c * BLOCK + j];
                }
            }

            if (p == 0) {
                for (int i = 0; i < BLOCK; i++)
                    for (int j = 0; j < BLOCK; j++) {
                        local_A[i][j] = send_A[i][j];
                        local_B[i][j] = send_B[i][j];
                    }
            } else {
                MPI_Send(send_A, BLOCK * BLOCK, MPI_DOUBLE, p, 0, cart_comm);
                MPI_Send(send_B, BLOCK * BLOCK, MPI_DOUBLE, p, 1, cart_comm);
            }
        }
    } else {
        MPI_Recv(local_A, BLOCK * BLOCK, MPI_DOUBLE, 0, 0, cart_comm, MPI_STATUS_IGNORE);
        MPI_Recv(local_B, BLOCK * BLOCK, MPI_DOUBLE, 0, 1, cart_comm, MPI_STATUS_IGNORE);
    }

    
    int left, right, up, down;
    MPI_Cart_shift(cart_comm, 1, -1, &right, &left);
    MPI_Cart_shift(cart_comm, 0, -1, &down, &up);

    
    for (int step = 0; step < GRID_DIM; step++) {
        block_matmul_add(local_A, local_B, local_C);

        MPI_Sendrecv_replace(local_A, BLOCK * BLOCK, MPI_DOUBLE,
                             left, 10, right, 10, cart_comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv_replace(local_B, BLOCK * BLOCK, MPI_DOUBLE,
                             up, 20, down, 20, cart_comm, MPI_STATUS_IGNORE);
    }

    
    if (rank == 0) {
        for (int i = 0; i < BLOCK; i++)
            for (int j = 0; j < BLOCK; j++)
                C[coords[0] * BLOCK + i][coords[1] * BLOCK + j] = local_C[i][j];

        for (int p = 1; p < size; p++) {
            double recv_C[BLOCK][BLOCK];
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            MPI_Recv(recv_C, BLOCK * BLOCK, MPI_DOUBLE, p, 30, cart_comm, MPI_STATUS_IGNORE);

            for (int i = 0; i < BLOCK; i++)
                for (int j = 0; j < BLOCK; j++)
                    C[p_coords[0] * BLOCK + i][p_coords[1] * BLOCK + j] = recv_C[i][j];
        }

        sequential_matmul(A, B, C_ref);
        double max_err = 0.0;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                if (fabs(C[i][j] - C_ref[i][j]) > max_err)
                    max_err = fabs(C[i][j] - C_ref[i][j]);

        printf(" 4-step 25x25 block multiplication: Max error = %e\n", max_err);
        printf("\nTop-left 5x5 of Matrix A:\n");
for (int i = 0; i < 5; i++) {
    for (int j = 0; j < 5; j++) printf("%4.0f ", A[i][j]);
    printf("\n");
}

printf("\nTop-left 5x5 of Matrix B:\n");
for (int i = 0; i < 5; i++) {
    for (int j = 0; j < 5; j++) printf("%4.0f ", B[i][j]);
    printf("\n");
}

printf("\nTop-left 5x5 of Result Matrix C:\n");
for (int i = 0; i < 5; i++) {
    for (int j = 0; j < 5; j++) printf("%6.0f ", C[i][j]);
    printf("\n");
}
    } else {
        MPI_Send(local_C, BLOCK * BLOCK, MPI_DOUBLE, 0, 30, cart_comm);
    }

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}