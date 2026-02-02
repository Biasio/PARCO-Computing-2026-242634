#include "MPI_functions.h"

#if LOGGING
uint64_t sent_count=0;
uint64_t recv_count=0;
#endif

int Init_checks(int* arg_num, char **argv, const int comm_count, const int rank){
		// check for comm size
	if(comm_count<2)
	{
        if(rank == 0) fprintf(stderr,
                        "ERROR: launch mpiexec with at least 2 processes!\n");
        return EXIT_FAILURE;
	}

	//check for program arguments
	if (*arg_num != 3)
	{
        if(rank == 0) fprintf(stderr,
			            "\nUsage: Program <path-to-mtx-file> <openmp-num-of-threads>\n>");
        return EXIT_FAILURE;
	}

    ///////////// OpenMP Setup //////////////////
	long int thread_count = strtol(argv[2], NULL, 10);

	if(omp_get_max_threads() < thread_count)
	{
        #if LOGGING
            fprintf(log_ptr,
                "WARNING: thread count is too big, this machine max "
                "threads count is: %d.\n", omp_get_max_threads());
        #endif
        thread_count = omp_get_max_threads();
	}
	//omp_set_schedule(omp_sched_dynamic,1);
	omp_set_num_threads(thread_count);
    #if LOGGING
            fprintf(log_ptr,
                "The thread count is set to %ld\n", thread_count);
    #endif

	return EXIT_SUCCESS;
}



int master_init_mtx_vec(char** argv, CSR_MATRIX* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr){
    // init of matrix and vector
    int ret_code=EXIT_FAILURE;

    #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for read_matrix_MTX(%s,...)\n", argv[1]);
	#endif
    ret_code = read_matrix_MTX(argv[1], csr_ptr);
    if (ret_code != EXIT_SUCCESS) goto cleanup;

    #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for init_rand_VEC\n");
	#endif
    ret_code = init_rand_VEC(vec_ptr,
                csr_ptr->col_dim, 
                '0');
    if (ret_code != EXIT_SUCCESS) goto cleanup;

     #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for init_VEC\n");
	#endif
    ret_code = init_VEC(result_ptr, (csr_ptr->indptr_length -1));
    if (ret_code != EXIT_SUCCESS) goto cleanup;

    return EXIT_SUCCESS;

    cleanup:
    clean_CSR_MTX(csr_ptr);
    clean_VECTOR(vec_ptr);
    #if LOGGING
    fprintf(log_ptr, "ERROR in master_init_mtx_vec, a function call" 
        "has returned an error\n");
    #endif
    return EXIT_FAILURE;
}



uint32_t workers_job_size(const int rank, const int comm_size, const uint32_t rows_count){

    if(rank <= 0 || comm_size <= 1 || rows_count <=0)
    {
        #if LOGGING
        fprintf(log_ptr, "ERROR in workers_job_size, wrong parameters' values:\n"
            "rank=%" PRIu32 ", comm_size=%d, rows_count=%" PRIu32 "\n", 
            rank, comm_size, rows_count); 
        #endif  
        return 0;
    }

    uint32_t worker_rank = rank - 1;
    uint32_t workers_count = comm_size - 1;
    // Calculate the minimum rows everyone gets
    // (workers_count = comm_size - masters_count)
    uint32_t job_size = rows_count / workers_count;

    // calculate how many left rows exist
    uint32_t left_jobs = rows_count % workers_count;

    // If this worker's index (-1 because now 0-indexed) is 
    // less than the number of left jobs, 
    // they pick up one extra row.
    if (worker_rank < left_jobs) {
        ++job_size;
    }

    #if LOGGING
        fprintf(log_ptr, "LOGGING workers_job_size: worker %d has "
            "%" PRIu32 " jobs\n", worker_rank, job_size);
    #endif
    return job_size;
}



int Bcast_vector(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int rank, const int comm_size, uint32_t *job_count){
    int ret_code = EXIT_FAILURE;

    // send vec_b length this allows to allocate necessary space for 
    // further communications
    // NOTE: only rank 0 sends other receives in a same named buffer variable (local to the ranks).
    #if LOGGING
        fprintf(log_ptr,
        "LOGGING in Bcast_vector: bcast for vec_ptr->length\n");
    #endif
    ret_code = MPI_Bcast( &(vec_ptr->length),
                1,
                MPI_UINT32_T,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS) 
    {
        #if LOGGING
            fprintf(log_ptr,
            "ERROR in Bcast_vector, bcast for vec_ptr->length failed\n");
        #endif
        goto cleanup;
    }

    // send result_vec length (=mtx row size), this allows to allocate necessary space for 
    // further communications.
    // NOTE: only rank 0 sends other receives in a same named buffer variable (local to the ranks).
    #if LOGGING
        if(rank == 0) 
        {
            sent_count++;
        }   
        else 
        {
            recv_count++;
        }
        fprintf(log_ptr,
        "LOGGING in Bcast_vector: bcast for result_ptr->length\n");
    #endif

    ret_code = MPI_Bcast( &(result_ptr->length),
                1,
                MPI_UINT32_T,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in Bcast_vector, bcast for result_ptr->length failed\n");
        #endif
        goto cleanup;
    } 

    #if LOGGING
        if(rank == 0) 
        {
            sent_count++;
        }   
        else 
        {
            recv_count++;
        }
    #endif

    if(rank != 0)
    {
        *job_count = workers_job_size(rank, comm_size, result_ptr->length);
        if(*job_count <= 0) goto cleanup;

        // ranks different from 0 
        // have to allocate the space necessary 
        // for receiving vector data and for result vec
        ret_code = init_VEC(vec_ptr, vec_ptr->length);
        if (ret_code != EXIT_SUCCESS)  goto cleanup;
        
        //init to all zeroes
        ret_code = init_rand_VEC(result_ptr, *job_count, '2'); 
        if (ret_code != EXIT_SUCCESS) goto cleanup;

        ret_code = init_CSR_ROW(csr_ptr, vec_ptr->length);
        if (ret_code != EXIT_SUCCESS) goto cleanup;
    }

    // send vector data values as bcast
    // NOTE: only rank 0 sends, others receive in a same
    // named buffer variable (local to the ranks).
    #if LOGGING
        fprintf(log_ptr,
        "LOGGING in Bcast_vector: bcast for vec_ptr->val\n");
    #endif

    ret_code = MPI_Bcast( (vec_ptr->val),
                (vec_ptr->length),
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
            "ERROR in Bcast_vector, bcast for vec_ptr->val failed\n");
        #endif
        goto cleanup;
    }

    #if LOGGING
        if(rank == 0) 
        {
            sent_count++;
        }   
        else 
        {
            recv_count++;
        }
    #endif


    return EXIT_SUCCESS;

    cleanup:
    #if LOGGING
        fprintf(log_ptr,
            "ERROR in Bcast_vector, a function call has returned an error\n");
    #endif
    return EXIT_FAILURE;
}



int master_mode(CSR_MATRIX *csr_matrix_a, VECTOR* result_vec, const int comm_size){

    int ret_code = EXIT_FAILURE;
    #if LOGGING
		fprintf(log_ptr, "LOGGING master_mode: call for master_TX_data\n");
	#endif
    ret_code = master_TX_data(csr_matrix_a, comm_size);
    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in master_mode, master_TX_data has returned an error\n");
        #endif
        return EXIT_FAILURE;
    }

    #if LOGGING
		fprintf(log_ptr, "LOGGING master_mode: call for master_RX_data\n");
	#endif
    ret_code = master_RX_data(result_vec, comm_size);
    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in master_mode, master_RX_data has returned an error\n");
        #endif
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

// due array, uno  per job_count (indexed con numero worker rank) per il displacement , e un array con i nnz totali in tutti i work job dello stesso rank (indexed sempre x worker rank) che mi da il count per lo scatterv

/*
Potre:
1) costruire un array di job_count (indexed con numero worker rank) per il count nello scatterv
2) quello che mando é prima l'index col, e poi il val. (due scatterv separati con lo stesso count array).
3) Devo sapere i nnz quindi dovrei avere un array da mandare sempre con scattv con il numero di nnz pero ordinato gia'
*/

int master_TX_data(CSR_MATRIX *csr_matrix_a, const int comm_size){
    int ret_code = EXIT_FAILURE;
    MPI_Request request;
    uint32_t buffer[2];

    #if LOGGING
        uint32_t empty_rows=0;
    #endif

    if (csr_matrix_a->indptr_length < 2)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in master_TX_data, indptr_length < 2\n");
        #endif
        return EXIT_FAILURE;
    }
    // Rank 0 sends matrix entries with 1D partitioning.

    //cycle through rows (indptr_length-1)
    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in master_TX_data, started transmission of jobs\n");
    #endif
    for(uint32_t i=0; i < (csr_matrix_a->indptr_length -1); ++i)
    {
        // cycle through ranks in comm_size -1 (rank 0
        // is the master not a worker) and
        // add 1 of offset to avoid dest_rank = 0.
        int dest_rank = i % (comm_size - 1) + 1;
    
        // calculate nnz for the i-indexed row
        uint32_t nz_row = csr_matrix_a->indptr[(i+1)] - csr_matrix_a->indptr[i];
        uint32_t nz_offset = csr_matrix_a->indptr[i];
       
        buffer[0] = i;
        buffer[1] = nz_row;

        //If there's at least a non zero element in this row

        // if there is at least a nz value matching the row of the matrix in the vector, 
        // start transmittinng the rows or otherwise skip the transmission.

        // send global row index
        #if LOGGING && EXTENDED_LOGGING
		    fprintf(log_ptr, "EXTENDED_LOGGING in master_TX_data: Send TAG DATA_ROW_INFO\n");
	    #endif
        ret_code = MPI_Send(buffer,
                    2,
                    MPI_UINT32_T,
                    dest_rank,
                    TAG_DATA_ROW_INFO,
                    MPI_COMM_WORLD);

        if(ret_code != MPI_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_TX_data, MPI_Send(&i.. has returned an error\n");
            #endif
            return EXIT_FAILURE;
        }

        #if LOGGING
            sent_count++;
        #endif

        if( nz_row > 0 )
        {
            // send global col index for the
            // current row if there is at least one nz
            #if LOGGING && EXTENDED_LOGGING
		        fprintf(log_ptr, "EXTENDED_LOGGING in master_TX_data: Isend TAG DATA_COL_INDEX\n");
	        #endif
            ret_code = MPI_Send(&(csr_matrix_a->col_index[nz_offset]),
                        nz_row,
                        MPI_UINT32_T,
                        dest_rank,
                        TAG_DATA_COL_INDEX,
                        MPI_COMM_WORLD);

            if(ret_code != MPI_SUCCESS)
            {
                #if LOGGING
                    fprintf(log_ptr,
                        "ERROR in master_TX_data, MPI_Isend(&col_index.." 
                        "has returned an error\n");
                #endif
                return EXIT_FAILURE;
            };

            // send val array of length
            // nnz found in the current row
            #if LOGGING && EXTENDED_LOGGING
		        fprintf(log_ptr, "EXTENDED_LOGGING in master_TX_data: Isend TAG DATA_NZ_VALUE\n");
	        #endif
            ret_code = MPI_Send(&(csr_matrix_a->val[nz_offset]),
                        nz_row,
                        MPI_DOUBLE,
                        dest_rank,
                        TAG_DATA_NZ_VALUE,
                        MPI_COMM_WORLD);
            
            if(ret_code != MPI_SUCCESS)
            {
                #if LOGGING
                    fprintf(log_ptr,
                        "ERROR in master_TX_data, MPI_Isend(&val.." 
                        "has returned an error\n");
                #endif
                return EXIT_FAILURE;
            };
            #if LOGGING
                sent_count+=2;
            #endif
        }
        else 
        {
            #if LOGGING
                empty_rows++;
            #endif
        }
    }
    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in master_TX_data, empty rows skipped: %" PRIu32 "\n", empty_rows);
    #endif
    return EXIT_SUCCESS;
}



int master_RX_data(VECTOR* result_vec, const int comm_size){
    int ret_code = EXIT_FAILURE;
    MPI_Status status;
    uint32_t workers_count = comm_size-1;

    // allocate a buffer that has the max job size (the one of the first worker).
    uint32_t job_size = workers_job_size(1, comm_size, result_vec->length);
    if(job_size < 1) 
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in master_RX_data, workers_job_size has returned an int <= 0\n");
        #endif
        goto cleanup;
    }

    double* buffer = (double*) malloc(job_size*sizeof(double));
    if (IsPointerNull(buffer) != EXIT_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in master_RX_data, allocation of the buffer failed\n");
        #endif
        goto cleanup;
    }
    
    for(uint32_t j=0; j < workers_count; ++j)
    {
        uint32_t worker_rank = 0;
        // check arriving rank
        #if LOGGING
		    fprintf(log_ptr, "LOGGING master_RX_data: call to MPI_Probe\n");
	    #endif
        ret_code = MPI_Probe(MPI_ANY_SOURCE, TAG_SENDBACK, MPI_COMM_WORLD, &status);
        if (ret_code != MPI_SUCCESS){
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data, MPI_Probe has returned an error\n");
            #endif
            goto cleanup;
        }

        // MPI_SOURCE -1 indicates the 0-index of first job for each worker (rank number)
        worker_rank = (status.MPI_SOURCE -1);
        job_size = workers_job_size(status.MPI_SOURCE, comm_size, result_vec->length);
        if (job_size < 1) 
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data, workers_job_size has returned a value <= 0\n");
            #endif
            goto cleanup;
        }
        #if LOGGING
		    fprintf(log_ptr, "LOGGING master_RX_data: Recv TAG SENDBACK from %d\n", status.MPI_SOURCE);
	    #endif
        ret_code = MPI_Recv(buffer,
                    job_size,
                    MPI_DOUBLE,
                    status.MPI_SOURCE,
                    TAG_SENDBACK,
                    MPI_COMM_WORLD, 
                    MPI_STATUS_IGNORE);

        if (ret_code != MPI_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data, MPI_Recv(buffer.. has returned an error\n");
            #endif
            goto cleanup;
        }

        #if LOGGING
            recv_count++;
        #endif

        uint32_t global_index = worker_rank;

        for (uint32_t c=0; c < job_size; ++c)
        {
            result_vec->val[global_index] = buffer[c];
            global_index += workers_count;
        }
    }
    return EXIT_SUCCESS;

    cleanup:
    free(buffer);
    return EXIT_FAILURE;
}



int worker_mode(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int comm_size, const int rank){
    int ret_code = EXIT_FAILURE;
    double t=0;
    MPI_Status status;

    uint32_t counter=0;
    uint32_t job_count = result_ptr->length;

    while (counter < job_count)
    {
        // check the arriving message, without mark it as viewed.
        // If no message is arriving it blocks execution till one arrives.
        #if LOGGING && EXTENDED_LOGGING
		    fprintf(log_ptr, "EXTENDED_LOGGING in worker_mode: call to MPI_Probe\n");
	    #endif
        ret_code = MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        if (ret_code != MPI_SUCCESS) 
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in worker_mode: MPI_Probe has returned an error\n");
            #endif
            return EXIT_FAILURE;
        }

        if(status.MPI_TAG == TAG_DATA_ROW_INFO)
        {
            #if LOGGING && EXTENDED_LOGGING
		        fprintf(log_ptr, "EXTENDED_LOGGING in worker_mode: TAG_DATA_ROW_INFO probed, call for worker_RX_data\n");
	        #endif
            ret_code = worker_RX_data(csr_ptr, vec_ptr);
            if (ret_code != MPI_SUCCESS)
            {
                #if LOGGING
                    fprintf(log_ptr,
                        "ERROR in worker_mode: worker_RX_data has returned an error\n");
                #endif
                return EXIT_FAILURE;
            }
            // start spmv on this row and return to check messages
            #if LOGGING && EXTENDED_LOGGING
		        fprintf(log_ptr, "EXTENDED_LOGGING in worker_mode: call for spmv\n");
	        #endif

            #if OPENMP
                ret_code = Spmv_OPENMP(csr_ptr, vec_ptr, &t, result_ptr, comm_size);
            #else
                ret_code = Spmv_SERIAL(csr_ptr, vec_ptr, &t, result_ptr, comm_size);
            #endif

            if (ret_code != MPI_SUCCESS) 
            {
                #if LOGGING
                    fprintf(log_ptr,
                        "ERROR in worker_mode: Spmv_OPENMP has returned an error\n");
                #endif
                return EXIT_FAILURE;
            }
            
            ++counter;
        }
        else
        {
            #if LOGGING
            fprintf(log_ptr,
                "ERROR in worker_mode: communications in %d"
                "has arrived in wrong order or has been lost,\n"
                "Arrived tag: %d\n", rank , status.MPI_TAG);
            #endif
                return EXIT_FAILURE;
        }
    }
    //start routine to send back data
    #if LOGGING
        fprintf(log_ptr, "LOGGING worker_mode: call for worker_TX_data\n");
    #endif
    ret_code = worker_TX_data(result_ptr);
    if (ret_code != MPI_SUCCESS) 
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in worker_mode: worker_TX_data has returned an error\n");
        #endif
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}



int worker_RX_data(CSR_ROW* csr_ptr, VECTOR* vec_ptr){
    uint32_t buffer[2];
    int ret_code = EXIT_FAILURE;

    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING in worker_RX_data: Recv TAG DATA_ROW_INFO\n");
    #endif
    ret_code = MPI_Recv(&buffer, 
                2,
                MPI_UINT32_T,
                0,
                TAG_DATA_ROW_INFO,
                MPI_COMM_WORLD,
                MPI_STATUS_IGNORE);

    if (ret_code != MPI_SUCCESS) 
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in worker_RX_data: MPI_Recv(&buffer... has returned an error\n");
        #endif
        return EXIT_FAILURE;
    }

    #if LOGGING
            recv_count++;
    #endif

    csr_ptr->global_row = buffer[0];
    csr_ptr->nnz = buffer[1];

    if (csr_ptr->nnz >0)
    {
        // check if nnz exceeds mtx col size
        if(csr_ptr->nnz >= vec_ptr->length)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in worker_RX_data: nnz exceeds vec_ptr->length\n");
            #endif
            return EXIT_FAILURE;
        }

        #if LOGGING && EXTENDED_LOGGING
            fprintf(log_ptr, "EXTENDED_LOGGING in worker_RX_data: Recv TAG DATA_COL_INDEX\n");
        #endif
        ret_code = MPI_Recv(csr_ptr->col_index,
                    csr_ptr->nnz,
                    MPI_UINT32_T,
                    0,
                    TAG_DATA_COL_INDEX,
                    MPI_COMM_WORLD, 
                    MPI_STATUS_IGNORE);

        if (ret_code != MPI_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in worker_RX_data: MPI_Recv(&col_index... has returned an error\n");
            #endif
            return EXIT_FAILURE;
        }

        // check if nnz exceeds mtx col size
        if(csr_ptr->nnz >= vec_ptr->length){
            #if LOGGING
                fprintf(log_ptr, "ERROR worker_RX_data: nnz exceeds vec_ptr->length\n");
            #endif
            return EXIT_FAILURE;
        } 

        #if LOGGING && EXTENDED_LOGGING
            fprintf(log_ptr, "EXTENDED_LOGGING in worker_RX_data: Recv TAG DATA_NZ_VALUE\n");
        #endif
        ret_code = MPI_Recv(csr_ptr->val,
                    csr_ptr->nnz,
                    MPI_DOUBLE,
                    0,
                    TAG_DATA_NZ_VALUE,
                    MPI_COMM_WORLD, 
                    MPI_STATUS_IGNORE);

        if (ret_code != MPI_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in worker_RX_data: MPI_Recv(&val... has returned an error\n");
            #endif
            return EXIT_FAILURE;
        }
        #if LOGGING
            recv_count+=2;
        #endif
    }
    return EXIT_SUCCESS;
}



int worker_TX_data(VECTOR* result_ptr){
    int ret_code = EXIT_FAILURE;

    // send the result vector (has count = length of job_count)
    #if LOGGING
        fprintf(log_ptr, "LOGGING worker_TX_data: Send TAG SENDBACK to master\n");
    #endif
    ret_code = MPI_Send(
        result_ptr->val,
        result_ptr->length,
        MPI_DOUBLE,
        0,
        TAG_SENDBACK,
        MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS) 
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in worker_TX_data: MPI_Send(&col_val... has returned an error\n");
        #endif
        return EXIT_FAILURE;
    }
    #if LOGGING
        sent_count++;
    #endif

    return EXIT_SUCCESS;
}