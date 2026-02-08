#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "Functions.h"
#include "MPI_functions.h"

#define ROUNDS 10 // MUST BE 2 OR GREATHER!

#define WARMUP_ROUNDS 3

#ifndef PROFILING
    #define PROFILING 0
#endif


struct sample{
    double Tcomp;
    double Wtime;
    double Tcomm;
};


#if LOGGING
extern uint64_t sent_count;
extern uint64_t recv_count;
#endif


extern struct sample SAMPLE[ROUNDS];
extern int run;

extern FILE* csv_ptr;


int main_benchmark
    (COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, 
    VECTOR_UINT* csr_indptr, MATRIX_INFO* mtx_info, 
    const int rank, const int comm_size, MPI_Datatype* mpi_coo_entry);


int compute_and_save_metrics
    (MATRIX_INFO* mtx_info, VECTOR* vec_ptr, VECTOR* result_ptr, 
    VECTOR_UINT* csr_indptr, const int rank, const int comm_size, char** argv);

#endif
