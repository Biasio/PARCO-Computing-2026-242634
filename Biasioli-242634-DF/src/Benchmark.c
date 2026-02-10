#include "Benchmark.h"


FILE* csv_ptr=NULL;

struct sample SAMPLE[ROUNDS];
int run;


#if LOGGING
uint64_t sent_count=0;
uint64_t recv_count=0;
#endif


int main_benchmark(COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, VECTOR_UINT* csr_indptr, MATRIX_INFO* mtx_info, const int rank, const int comm_size, MPI_Datatype* mpi_coo_entry){

    int ret_code = EXIT_FAILURE;
    double t_start = 0.0;

    for (run=0; run < ROUNDS; ++run)
    {
        #if LOGGING
        sent_count=0;
        recv_count=0;
        #endif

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
        

        #if LOGGING
            fprintf(log_ptr, "LOGGING main_benchmark: call for collective_scatter_mtx\n");
        #endif

        ret_code = collective_scatter_mtx(mpi_coo_entry, mtx_info, coo_ptr, vec_ptr, result_ptr, rank, comm_size);
        if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
            
        

        if (rank != 0)
        {
            #if PROFILING
            MPI_Barrier(MPI_COMM_WORLD);
            #endif
            ret_code = vector_halo_list(coo_ptr, mtx_info->nnz, vec_ptr, result_ptr);
            if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
        
            #if PROFILING
            MPI_Barrier(MPI_COMM_WORLD);
            #endif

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

            ret_code = vector_halo_response( mtx_info, vec_ptr, comm_size);
            if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;

            #if PROFILING
            MPI_Barrier(MPI_COMM_WORLD);
            if(rank==0) SAMPLE[run].Tcomm += MPI_Wtime() - t_start;
            #endif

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
    
    #if !PROFILING
        // save the MAX compute time across all workers in the rank (round indexed)
        double temp_buffer = 0.0;
        if (rank ==0 ) SAMPLE[run].Tcomp = 0.0; // This root value shouldn't interfere with the reduction

        #if LOGGING
            fprintf(log_ptr, "LOGGING in main_benchmark: MPI_Reduce started\n");
        #endif
        ret_code = MPI_Reduce(
                    &(SAMPLE[run].Tcomp), 
                    &temp_buffer,
                    1, 
                    MPI_DOUBLE,
                    MPI_MAX, 
                    0, 
                    MPI_COMM_WORLD);

        if (ret_code != MPI_SUCCESS) 
        {
            #if LOGGING
                fprintf(log_ptr, "ERROR in main_benchmark: MPI_Reduce failed\n");
            #endif
            return EXIT_FAILURE;
        }

        SAMPLE[run].Tcomp = temp_buffer;
    #endif

    //free memory across rounds, otherwise program will consume a lot of ram

    if(rank != 0) 
    {
        free(vec_ptr->val);
        free(result_ptr->val);
        free(csr_indptr->val);
        free(*coo_ptr);

        vec_ptr->val = NULL;
        result_ptr->val = NULL;
        csr_indptr->val = NULL;
        *coo_ptr = NULL;
    }
    #if LOGGING
        fprintf(log_ptr, "Rank %d: tot sent: %" PRIu64 ", tot recv: %" PRIu64 "\n", rank, sent_count, recv_count);
    #endif
    
    MPI_Barrier(MPI_COMM_WORLD);
    }

    return EXIT_SUCCESS;
}



int compute_and_save_metrics(MATRIX_INFO* mtx_info, VECTOR* vec_ptr, VECTOR* result_ptr, VECTOR_UINT* csr_indptr, const int rank, const int comm_size, char** argv){
    int ret_code = EXIT_SUCCESS;

    double* Tcomp_averages = NULL;
    double* ranks_mem_load = NULL;

    struct sample Average = {0.0, 0.0, 0.0};
    double mem_load = 0.0;

    if (rank == 0)
    {
        #if !PROFILING
            // make averages of the max Tcomp time across rounds
            for(int k=0; k< ROUNDS; ++k)
            {
                Average.Tcomp += SAMPLE[k].Tcomp;
                Average.Wtime += SAMPLE[k].Wtime;
            }

            Average.Tcomp = Average.Tcomp / ROUNDS;
            Average.Wtime = Average.Wtime / ROUNDS;
        #else
            for(int k=0; k< ROUNDS; ++k)
            {
                Average.Tcomm += SAMPLE[k].Tcomm;
            }
            Average.Tcomm = Average.Tcomm / ROUNDS;

            Tcomp_averages = (double*)malloc(comm_size * sizeof(double));
            if( IsPointerNull(Tcomp_averages) != EXIT_SUCCESS )
            {
                #if LOGGING
                    fprintf(log_ptr, "ERROR in compute_and_save_metrics: cannot allocate Tcomp_averages array\n");
                #endif
                return EXIT_FAILURE;
            }

            ranks_mem_load = (double*) calloc(comm_size, sizeof(double));
            if( IsPointerNull(ranks_mem_load) != EXIT_SUCCESS )
            {
                #if LOGGING
                    fprintf(log_ptr, "ERROR in compute_and_save_metrics: cannot allocate ranks_mem_load array\n");
                #endif
                ret_code = EXIT_FAILURE;
                goto cleanup;
            }

            mem_load = (mtx_info->nnz) * sizeof(double) +          // coo mtx val array
                        (mtx_info->nnz) * sizeof(double) +          // coo mtx roe_indx array
                        (mtx_info->nnz) * sizeof(uint32_t) +        // coo mtx col_indx array
                        (vec_ptr->length) * sizeof(double) +        // vector array
                        (result_ptr->length) * sizeof(double);      // result vec array
        #endif

    }
    else
    {
        #if PROFILING
            // for each worker rank makes the average of Tcomp across runs
            // I need this for load balancing analysis
            for (int j=1; j < ROUNDS; ++j)
            {
                SAMPLE[0].Tcomp += SAMPLE[j].Tcomp;
            }
            SAMPLE[0].Tcomp = SAMPLE[0].Tcomp / ROUNDS;
            
            // Count memory footprint per worker rank
            mem_load = vec_ptr->length *sizeof(double)+
                        result_ptr->length *sizeof(double)+
                        csr_indptr->length *sizeof(double)+
                        mtx_info->nnz *sizeof(COO_ENTRY);
            
        #endif
    }

    #if PROFILING
        #if LOGGING
            fprintf(log_ptr, "LOGGING in compute_and_save_metrics: MPI_Gather started\n");
        #endif
        ret_code = MPI_Gather(
                    &(SAMPLE[0].Tcomp),
                    1,
                    MPI_DOUBLE,
                    Tcomp_averages,
                    1,
                    MPI_DOUBLE,
                    0,
                    MPI_COMM_WORLD);

        if (ret_code != MPI_SUCCESS) 
        {
            ret_code = EXIT_FAILURE; 
            #if LOGGING
                fprintf(log_ptr, "ERROR in compute_and_save_metrics: MPI_Gather Tcomp failed\n");
            #endif
            goto cleanup;
        }

        ret_code = MPI_Gather(
                    &mem_load,
                    1,
                    MPI_DOUBLE,
                    ranks_mem_load,
                    1,
                    MPI_DOUBLE,
                    0,
                    MPI_COMM_WORLD);

        if (ret_code != MPI_SUCCESS) 
        {
            ret_code = EXIT_FAILURE; 
            #if LOGGING
                fprintf(log_ptr, "ERROR in compute_and_save_metrics: MPI_Gather failed mem_load\n");
            #endif
            goto cleanup;
        }
    #endif

    // Compute AI and FLOPS
    if(rank ==0)
    {
         int thread_count = 1;
        #if OPENMP
            char* env_threads = getenv("OMP_NUM_THREADS");
            if (env_threads != NULL) {
                thread_count = atoi(env_threads);
            } else {
                thread_count = 0;
            }
        #endif

        double Sparsity = 1.0 - ( (double) (mtx_info->nnz) / ((double) (mtx_info->col_dim) * (mtx_info->row_dim)));
        Sparsity = Sparsity * 100.0;

        #if !PROFILING
            uint64_t FP_count = (mtx_info->nnz) * 2.0; // one multiplication and one sum per nz element

            uint64_t MemoryAccess = (mtx_info->nnz) * sizeof(double) +          // coo mtx val array
                                    (mtx_info->nnz) * sizeof(uint32_t) +        // coo mtx col_indx array
                                    (mtx_info->row_dim +1) * sizeof(uint32_t) + // indptr array (sum for all the rank, so as if it's global)
                                    (vec_ptr->length) * sizeof(double) +        // vector array
                                    (result_ptr->length) * sizeof(double);      // result vec array

            //NOTE cast can theoretically truncate some bits from Memory Access, but for the current max matrix size it's safe! 
            double ArithmIntensity =  ((double) FP_count) / ((double) MemoryAccess); // in FLOP per Byte

            double GFlops =  ( ((double) FP_count) / Average.Tcomp) / ((double) 1e9); // GFlop/seconds
            GFlops = GFlops / ((double) (thread_count * comm_size)); //Normalize to degree of parallelism

            fprintf(csv_ptr, "%s,%" PRIu32 ",%" PRIu32 ",%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f\n", 
                argv[1],            // matrix name
                mtx_info->row_dim, // Global Rows
                mtx_info->nnz,     // Global NNZ
                Sparsity,           // number of zeroes
                comm_size,         // MPI Ranks
                thread_count,       // Threads
                Average.Tcomp,      // The reduced max comp time on average
                Average.Wtime,      // The average Wtime across runs
                ArithmIntensity,    // Arithmetic intensity
                GFlops               // Calculated GFLOPS normalized
            );

        #else

            for(int w=1; w < comm_size; ++w) // data for rank 0 is garbage so start from 1
            {
                double CommVSComp = Average.Tcomm / Tcomp_averages[w];

                mem_load = 100.0 *(ranks_mem_load[w] / ranks_mem_load[0]);

                fprintf(csv_ptr, "%s,%" PRIu32 ",%" PRIu32 ",%.6f,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    argv[1],            // matrix path
                    mtx_info->row_dim, // Global Rows
                    mtx_info->nnz,     // Global NNZ
                    Sparsity,           // number of zeroes
                    comm_size,          // MPI Ranks
                    thread_count,       //Threads
                    (w+1),              // Rank ID
                    Tcomp_averages[w],
                    Average.Tcomm,
                    CommVSComp,
                    ranks_mem_load[w],
                    mem_load
                );
            }

        #endif
    }


    cleanup:
    #if PROFILING
        if(rank==0) 
        {
            free(Tcomp_averages);
        }
    #endif
    if (ret_code != EXIT_FAILURE) return EXIT_SUCCESS;
    return EXIT_FAILURE;
}