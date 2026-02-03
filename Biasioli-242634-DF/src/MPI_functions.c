#include "MPI_functions.h"

#if LOGGING
uint64_t sent_count=0;
uint64_t recv_count=0;
#endif

MPI_Datatype mpi_coo_entry;

int create_mpi_coo_type() {
    // https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man3/MPI_Type_create_struct.3.html
    int ret_code = EXIT_SUCCESS;
    // 3 members + 1 for the upper bound (UB) to handle padding
    int count = 3;
    
    // block lengths: 1 for each variable, 1 for the UB
    int blocklengths[] = {1, 1, 1};

    // MPI Datatypes corresponding to C types:
    MPI_Datatype types[] = {
        MPI_UINT32_T, 
        MPI_UINT32_T, 
        MPI_DOUBLE
    };
    
    // displacements relative to the start of the struct
    MPI_Aint displacements[3];
    
    displacements[0] = offsetof(COO_ENTRY, row);
    displacements[1] = offsetof(COO_ENTRY, col);
    displacements[2] = offsetof(COO_ENTRY, val);

    MPI_Datatype tmp_type;

    ret_code = MPI_Type_create_struct(count, blocklengths, displacements, types, &mpi_coo_entry);
    ret_code = MPI_Type_create_resized(tmp_type, 0, sizeof(COO_ENTRY), &mpi_coo_entry);
    MPI_Type_free(&tmp_type);

    // submit the datatype so it can be used in communication
    ret_code = MPI_Type_commit(&mpi_coo_entry);

    if (ret_code == MPI_SUCCESS) return EXIT_SUCCESS;
    return EXIT_FAILURE;
}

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



int master_init_mtx_vec(char** argv, COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, MATRIX_INFO* mtx_info){
    // init of matrix and vector
    int ret_code=EXIT_FAILURE;

    #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for read_matrix_MTX(%s,...)\n", argv[1]);
	#endif
    ret_code = read_matrix_MTX_COO(argv[1], coo_ptr, mtx_info);
    if (ret_code != EXIT_SUCCESS) goto cleanup;

    #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for init_rand_VEC\n");
	#endif
    ret_code = init_rand_VEC(vec_ptr,
                mtx_info->col_dim, 
                '0');
    if (ret_code != EXIT_SUCCESS) goto cleanup;

     #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for init_VEC\n");
	#endif
    ret_code = init_VEC(result_ptr, mtx_info->row_dim);
    if (ret_code != EXIT_SUCCESS) goto cleanup;

    return EXIT_SUCCESS;

    cleanup:
    free(*coo_ptr);
    free(vec_ptr);
    free(result_ptr);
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



int collective_Bcast_vector(MATRIX_INFO* mtx_info, VECTOR* vec_ptr, VECTOR* result_ptr, const int rank, const int comm_size){
    int ret_code = EXIT_FAILURE;
    uint32_t job_count = 0;

    uint32_t buffer[2];

    if (mtx_info->col_dim < 1 || mtx_info->row_dim < 1)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in collective_Bcast_vector, array length < 1\n");
        #endif
        return EXIT_FAILURE;
    }

    if(rank == 0) 
    {
        buffer[0] = mtx_info->col_dim;
        buffer[1] = mtx_info->row_dim;
    }

    // send vec_b length and result ptr length (=col_dim and =row_dim)
    // this allows to allocate necessary space for 
    // further communications
    #if LOGGING
        fprintf(log_ptr,
        "LOGGING in collective_Bcast_vector: bcast for vec_ptr->length and result_ptr->length\n");
    #endif

    ret_code = MPI_Bcast( buffer,
                2,
                MPI_UINT32_T,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS) 
    {
        #if LOGGING
            fprintf(log_ptr,
            "ERROR in collective_Bcast_vector, bcast for vec_ptr->length and result_ptr->length failed\n");
        #endif
        goto cleanup;
    }

    if (rank != 0)
    {
        mtx_info->col_dim = buffer[0];
        mtx_info->row_dim = buffer[1];
    }
    
    #if LOGGING
        if(rank == 0) 
        {
            ++sent_count;
        }   
        else 
        {
            ++recv_count;
        }
        fprintf(log_ptr,
        "LOGGING in collective_Bcast_vector: bcast for result_ptr->length\n");
    #endif

    if(rank != 0)
    {
        job_count = workers_job_size(rank, comm_size, mtx_info->row_dim);
        if(job_count <= 0)
        {
            #if LOGGING
                fprintf(log_ptr,
                "ERROR in collective_Bcast_vector: workers_job_size has returned <=0\n");
            #endif
            goto cleanup;
        } 

        // ranks different from 0 
        // have to allocate the space necessary 
        // for receiving vector data and for result vec
        ret_code = init_VEC(vec_ptr, mtx_info->col_dim);
        if (ret_code != EXIT_SUCCESS)  goto cleanup;
        
        //init to all zeroes
        ret_code = init_rand_VEC(result_ptr, job_count, '2'); 
        if (ret_code != EXIT_SUCCESS) goto cleanup;
    }

    // send vector data values as bcast
    // NOTE: only rank 0 sends, others receive in a same
    // named buffer variable (local to the ranks).
    #if LOGGING
        fprintf(log_ptr,
        "LOGGING in collective_Bcast_vector: bcast for vec_ptr->val\n");
    #endif

    // BCAST vector
    ret_code = MPI_Bcast( vec_ptr->val,
                vec_ptr->length,
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
            "ERROR in collective_Bcast_vector, bcast for vec_ptr->val failed\n");
        #endif
        goto cleanup;
    }

    #if LOGGING
        if(rank == 0) 
        {
            ++sent_count;
        }   
        else 
        {
            ++recv_count;
        }
    #endif

    #if LOGGING
		fprintf(log_ptr, "LOGGING in collective_Bcast_vector: Rank %d, vector broadcast complete\n", rank);
	#endif
    return EXIT_SUCCESS;

    cleanup:
    #if LOGGING
        fprintf(log_ptr,
            "ERROR in collective_Bcast_vector, a function call has returned an error\n");
    #endif
    free(vec_ptr);
    free(result_ptr);
    return EXIT_FAILURE;
}



int collective_scatter_mtx(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, const int rank, const int comm_size){
    int ret_code = EXIT_FAILURE;
    COO_ENTRY* coo = *coo_ptr;
    int *vcounts, *vdispl;
    int buffer;

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in master_TX_data, started transmission of jobs\n");
    #endif
    

    if(rank == 0)
    {
        // check for int overflow over the max job size (worker rank 0)
        if ( INT_MAX < workers_job_size(0, comm_size, mtx_info->row_dim) )
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_TX_data, array count[] for the Scatterv routine\n" 
                    "cannot hold this work size. Try to increase MPI processes numbers\n");
            #endif
            return EXIT_FAILURE;
        }

        // variable count for scatterv
        vcounts = (int*) malloc((comm_size)*sizeof(int));
        if (IsPointerNull(vcounts) != EXIT_SUCCESS) 
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_TX_data, cannot allocate vcounts\n");
            #endif
            goto cleanup;
        }
        // displacement for scatterv
        vdispl = (int*) malloc((comm_size)*sizeof(int));
        if (IsPointerNull(vdispl) != EXIT_SUCCESS) 
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_TX_data, cannot allocate vdispl\n");
            #endif
            goto cleanup;
        }
        
        uint32_t total_nnz = mtx_info->nnz;
        uint32_t total_row = mtx_info->row_dim;
        uint32_t row_end = 0;
        uint32_t k=0;

        vcounts[0] = 0;
        vdispl[0]  = 0;

        for (int r = 1; r < comm_size; ++r) 
        {
            row_end += workers_job_size(r, comm_size, total_row);
            uint32_t worker_nnz = 0;

            // loop through rows of coo struct array
            while (k < total_nnz)
            {
                if (coo[k].row < row_end) {
                    // entry is of the current worker rank
                    ++worker_nnz;
                    ++k;
                } else {
                    // skip to next worker rank
                    break; 
                }
            }
            vcounts[r] = worker_nnz;
            vdispl[r] = vdispl[r-1] + vcounts[r-1];
        }
    }
    else

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: scattering nz count per worker\n");
    #endif

    // scatter vcounts for mem allocation
    ret_code = MPI_Scatter(vcounts,
                1,
                MPI_INT,
                &buffer,
                1,
                MPI_INT,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in master_TX_data, Scatterv reported an error\n");
        #endif
        ret_code = EXIT_FAILURE;
        goto cleanup;
    }

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: received number of nz entries: %d\n", buffer);

        if(rank ==0){ ++sent_count; }
        else { ++recv_count; }

        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: starting scatterv for mtx data\n");
    #endif

    // worker rank should allocate mtx space
    if (rank !=0 )
    {
        mtx_info->nnz = buffer;

        coo = (COO_ENTRY*) malloc(buffer * sizeof(COO_ENTRY));
        if( IsPointerNull(coo) != EXIT_SUCCESS ) 
        {
            #if LOGGING
                fprintf(log_ptr, "ERROR in collective_scatter_mtx: cannot allocate coo matrix entries\n");
            #endif
            return EXIT_FAILURE;
	    }
    }
    
    //scatterv send
    ret_code = MPI_Scatterv(coo,
                vcounts,
                vdispl,
                mpi_coo_entry,
                coo,
                buffer,
                mpi_coo_entry,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in collective_scatter_mtx: Scatterv reported an error\n");
        #endif
        ret_code = EXIT_FAILURE;
        goto cleanup;
    }
    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: scatterv completed\n");

        if(rank ==0){ ++sent_count; }
        else { ++recv_count; }
    #endif
    
    cleanup:
    free(vcounts);
    free(vdispl);
    if (ret_code != EXIT_FAILURE) return EXIT_SUCCESS;
    
    free(coo);
    return EXIT_FAILURE;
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
            ++recv_count;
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



int worker_compute(MATRIX_INFO* mtx_info, COO_ENTRY** coo, VECTOR* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int comm_size, const int rank){
    int ret_code = EXIT_SUCCESS;
    // start spmv on this row and return to check messages
    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING in worker_mode: call for spmv\n");
    #endif

    double t;
    #if OPENMP
        ret_code = Spmv_OPENMP(mtx_info, 
            coo, 
            csr_indptr, 
            vec_ptr, 
            result_ptr, 
            comm_size, 
            &t);
    #else
        ret_code = Spmv_SERIAL(mtx_info, 
            coo, 
            csr_indptr, 
            vec_ptr, 
            result_ptr, 
            comm_size, 
            &t);
    #endif

    if (ret_code != EXIT_SUCCESS) 
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in worker_mode: Spmv_OPENMP has returned an error\n");
        #endif
        return EXIT_FAILURE;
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
        ++sent_count;
    #endif

    return EXIT_SUCCESS;
}