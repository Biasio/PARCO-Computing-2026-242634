#ifndef MPI_FUNCTIONS_H

#define MPI_FUNCTIONS_H

#include "Functions.h"
#include <mpi.h>
#include <stdbool.h>
#include <omp.h>



/*
The communications of data is sent with different tags:
	1 for the data,
    10 for the stop signal for saying no further data now,
    15 for signaling send back of data,
    20 for the end of all communication
*/


#define TAG_DATA_ROW_INDEX 2
#define TAG_DATA_NZ_COUNT 3
#define TAG_DATA_COL_INDEX 4
#define TAG_DATA_NZ_VALUE 5


#define TAG_COMPUTE 10
#define TAG_SENDBACK 20
#define TAG_END 50

typedef struct csr_row { //struct for storing CSR matrices' rows
		uint32_t global_row;
        uint32_t nnz;
		uint32_t* col_index;
		double* val;
} CSR_ROW;

int Init_checks(int* arg_num, char *argv, int* comm_count, int* rank);

int root_init_mtx_vec(char* arg, CSR_MATRIX* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr);

int workers_init_mem(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr);

int Bcast_vector(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, int *rank);

int TX_matrix(CSR_MATRIX *csr_matrix_a, VECTOR* vec_b, int *comm_size);

int RX_matrix(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr);

#endif
