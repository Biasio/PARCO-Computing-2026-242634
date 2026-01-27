#ifndef MPI_FUNCTIONS_H

#define MPI_FUNCTIONS_H

#include "Functions.h"
#include <mpi.h>
#include <stdbool.h>

int Init_checks(int* arg_num, int* comm_count, int* rank);

int data_distribute (CSR_MATRIX *csr_matrix_a, VECTOR* vec_b, int *comm_size, int *rank, MPI_Request request);


#endif
