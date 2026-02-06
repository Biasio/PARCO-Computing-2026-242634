#include "Benchmark.h"


FILE* csv_ptr=NULL;

struct sample SAMPLE;
int run;

int main_benchmark(COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, VECTOR_UINT* csr_indptr, MATRIX_INFO* mtx_info, const int rank, const int comm_size, MPI_Datatype* mpi_coo_entry){

    int ret_code = EXIT_FAILURE;
    double t_start = 0.0;

    for (run=0; run < ROUNDS; ++run)
    {
        SAMPLE[run].Tcomp = 0.0;
        SAMPLE[run].Wtime = 0.0;
        SAMPLE[run].Tcomm = 0.0;

    #if LOGGING
        fprintf(log_ptr, "\nLOGGING main_benchmark: Start of round %d\n", run);
    #endif

    //START WALLTIME (master)
    if(rank == 0) SAMPLE[run].Wtime = MPI_Wtime();

        // all ranks participate in the bcast for
        // the distribution of the vector
        #if LOGGING
            fprintf(log_ptr, "LOGGING main_benchmark: call for collective_Bcast_vector\n");
        #endif
        
        ret_code =  collective_Bcast_vector(mtx_info, vec_ptr, result_ptr, rank, comm_size);
        if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;

        #if LOGGING
            fprintf(log_ptr, "LOGGING main_benchmark: call for collective_scatter_mtx\n");
        #endif

        ret_code = collective_scatter_mtx(mpi_coo_entry, mtx_info, coo_ptr, rank, comm_size);
        if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;


        if (rank != 0)
        {
            #if LOGGING
                fprintf(log_ptr, "LOGGING main_benchmark: call for COO_to_CSR\n");
            #endif

            ret_code = COO_to_CSR(mtx_info, coo_ptr, csr_indptr, rank, comm_size);
            if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;

            for (int i=0; i< WARMUP_ROUNDS; ++i)
            {
                #if OPENMP
                    ret_code = Spmv_OPENMP
                #else
                    ret_code = Spmv_SERIAL
                #endif
                                (mtx_info,
                                coo_ptr,
                                csr_indptr,
                                vec_ptr,
                                result_ptr,
                                NULL);

                if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
            }

            #if LOGGING
                fprintf(log_ptr, "LOGGING main_benchmark:Finished warming up cache\n");
            #endif

        #if PROFILING
            for (int i=0; i<= WARMUP_ROUNDS; ++i)
            {
        #endif

            #if OPENMP
                ret_code = Spmv_OPENMP
            #else
                ret_code = Spmv_SERIAL
            #endif
                            (mtx_info,					
                            coo_ptr,
                            csr_indptr,
                            vec_ptr,
                            result_ptr,
                            &(SAMPLE[run].Tcomp));

        #if PROFILING
            }
        #endif

            if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
            
            #if PROFILING
                MPI_Barrier(MPI_COMM_WORLD);
            #endif

            ret_code = worker_TX_data(result_ptr);
            if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
        }
        else //master rank
        {
            #if PROFILING
                MPI_Barrier(MPI_COMM_WORLD);
                if(rank==0) t_start = MPI_Wtime();
            #endif
            ret_code = master_RX_data(mtx_info, result_ptr, comm_size);
            if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
            
            #if PROFILING
                if(rank==0) SAMPLE[run].Tcomm += MPI_Wtime() - t_start;
                // Doesn't need a barrier since the time is computed for the master
                // and the above master_RX_data exits only when master
                // has finished receiving
            #endif
        }
    
    if(rank == 0) SAMPLE[run].Wtime = MPI_Wtime() - SAMPLE[run].Wtime;
    
    // save the max_compute time across all workers
    ret_code = MPI_Reduce(
                &(SAMPLE[run].Tcomp), 
                &(SAMPLE[run].Tcomp),
                1, 
                MPI_DOUBLE, 
                MPI_MAX, 
                0, 
                MPI_COMM_WORLD);

    if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;

    //free memory across rounds, otherwise program will consume a lot of ram

    if(rank != 0) 
    {
        free(vec_ptr->val);
        free(result_ptr->val);
        free(csr_indptr->val);
        free(*coo_ptr);
    }
    #if LOGGING
        fprintf(log_ptr, "Rank %d: tot sent: %" PRIu64 ", tot recv: %" PRIu64 "\n", rank, sent_count, recv_count);
    #endif
    
    MPI_Barrier(MPI_COMM_WORLD);
    }

    return EXIT_SUCCESS;
}


void compute_metrics(MTX_INFO* mtx_info){

    struct sample Average = {0.0, 0.0, 0.0};
    double Flops = (mtx_info->nnz) * 2.0;

    // make averages
    for(int k=0; k< ROUNDS; ++k)
    {
        Average.Tcomp += SAMPLE[k].Tcomp;
        Average.Wtime += SAMPLE[k].Wtime;
        Average.Tcomm += SAMPLE[k].Tcomm;
    }

    Average.Tcomp = Average.Tcomp / ROUNDS;
    Average.Wtime = Average.Wtime / ROUNDS;
    Average.Tcomm = Average.Tcomm / ROUNDS;
}