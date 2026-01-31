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


#define TAG_START_DATA 20
#define TAG_END_DATA 21
#define TAG_SENDBACK 22
#define TAG_END 23

int Init_checks(int* arg_num, char **argv, const int comm_count, const int rank);

int master_init_mtx_vec(char** argv, CSR_MATRIX* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr);

uint32_t workers_job_size(const int rank, const int comm_size, const uint32_t rows_count);

int workers_init_mem(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr);

int Bcast_vector(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int rank, const int comm_size, uint32_t *job_count);

int master_mode(CSR_MATRIX *csr_matrix_a, VECTOR* result_vec, const int comm_size);

int master_TX_data(CSR_MATRIX *csr_matrix_a, const int comm_size);

int master_RX_data(VECTOR* result_vec, const int comm_size);

int worker_mode(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int comm_size, const int rank);

int worker_RX_data(CSR_ROW* csr_ptr, VECTOR* vec_ptr);

int worker_TX_data(VECTOR* result_ptr);

#endif
