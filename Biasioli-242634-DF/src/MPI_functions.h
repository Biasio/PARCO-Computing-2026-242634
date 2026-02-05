#ifndef MPI_FUNCTIONS_H

#define MPI_FUNCTIONS_H

#include "Functions.h"
#include <mpi.h>
#include <stdbool.h>
#include <omp.h>
#include <stddef.h>

#include "Benchmark.h"


/*
The communications of data is sent with different tags:
	1 for the data,
    10 for the stop signal for saying no further data now,
    15 for signaling send back of data,
    20 for the end of all communication
*/
#if OPENMP
    #define PROG_ARGC 3
#else
    #define PROG_ARGC 2
#endif


#define TAG_SENDBACK 1

#if LOGGING
extern uint64_t sent_count;
extern uint64_t recv_count;
#endif

int create_mpi_coo_type(MPI_Datatype* mpi_coo_entry);

int Init_checks(int* arg_num, char **argv, const int comm_count, const int rank);

int COO_to_CSR(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR_UINT* csr_indptr, const int rank, const int comm_size);

int master_init_mtx_vec(char** argv, COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, MATRIX_INFO* mtx_info, const int comm_size);

uint32_t workers_job_size(const int rank, const int comm_size, const uint32_t rows_count);

int collective_Bcast_vector(MATRIX_INFO* mtx_info, VECTOR* vec_ptr, VECTOR* result_ptr, const int rank, const int comm_size);

int collective_scatter_mtx(MPI_Datatype* mpi_coo_entry, MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, const int rank, const int comm_size);

int master_RX_data(MATRIX_INFO* mtx_info, VECTOR* result_vec, const int comm_size);

int worker_TX_data(VECTOR* result_ptr);

#endif
