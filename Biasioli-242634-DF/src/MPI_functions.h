#ifndef MPI_FUNCTIONS_H

#define MPI_FUNCTIONS_H

#include "Functions.h"
#include <mpi.h>
#include <stdbool.h>
#include <omp.h>
#include <stddef.h>


/*
The communications of data is sent with different tags:
	1 for the data,
    10 for the stop signal for saying no further data now,
    15 for signaling send back of data,
    20 for the end of all communication
*/

#define TAG_DATA_ROW_INFO 2
#define TAG_DATA_COL_INDEX 4
#define TAG_DATA_NZ_VALUE 5
#define TAG_SENDBACK 20

#if LOGGING
extern uint64_t sent_count;
extern uint64_t recv_count;
#endif

extern MPI_Datatype mpi_coo_entry;

int create_mpi_coo_type();

int Init_checks(int* arg_num, char **argv, const int comm_count, const int rank);

int master_init_mtx_vec(char** argv, COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, MATRIX_INFO* mtx_info);

uint32_t workers_job_size(const int rank, const int comm_size, const uint32_t rows_count);

int collective_Bcast_vector(MATRIX_INFO* mtx_info, VECTOR* vec_ptr, VECTOR* result_ptr, const int rank, const int comm_size);

int collective_scatter_mtx(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, const int rank, const int comm_size);

int master_RX_data(VECTOR* result_vec, const int comm_size);

int worker_compute(MATRIX_INFO* mtx_info, COO_ENTRY** coo, VECTOR* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int comm_size, const int rank);

int worker_TX_data(VECTOR* result_ptr);

#endif
