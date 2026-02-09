#include "MPI_functions.h"

int create_mpi_coo_type(MPI_Datatype* mpi_coo_entry) {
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
    MPI_Aint base, displacements[3];
    COO_ENTRY dummy;

    MPI_Get_address(&dummy, &base);
    MPI_Get_address(&dummy.row, &displacements[0]);
    MPI_Get_address(&dummy.col, &displacements[1]);
    MPI_Get_address(&dummy.val, &displacements[2]);

    displacements[0] = MPI_Aint_diff(displacements[0], base);
    displacements[1] = MPI_Aint_diff(displacements[1], base);
    displacements[2] = MPI_Aint_diff(displacements[2], base);

    MPI_Datatype tmp_type;

    ret_code = MPI_Type_create_struct(count, blocklengths, displacements, types, &tmp_type);
    ret_code = MPI_Type_create_resized(tmp_type, 0, sizeof(COO_ENTRY), mpi_coo_entry);
    MPI_Type_free(&tmp_type);

    // submit the datatype so it can be used in communication
    ret_code = MPI_Type_commit(mpi_coo_entry);

    if (ret_code == MPI_SUCCESS) return EXIT_SUCCESS;
    return EXIT_FAILURE;
}



int Init_checks(int* arg_num, const int comm_count, const int rank){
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
			            "\nUsage: Program <path-to-mtx-file> <csv-file-path>\n>");
        return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}


int COO_to_CSR(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR_UINT* csr_indptr, const int rank, const int comm_size){
	
	const uint32_t job_size = workers_job_size(rank, comm_size, mtx_info->row_dim);
	const uint32_t WorkersCount = comm_size-1;

	// Init a vector to all zeroes to use as indptr and reuse col_ind and val (already sorted)
	if ( init_VEC_UINT(csr_indptr, (job_size+1)) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in COO_to_CSR: cannot allocate coo matrix entries\n");
		#endif
		goto cleanup;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in COO_to_CSR: converting COO into CSR.\n");
	#endif

	for(uint32_t j=0; j < mtx_info->nnz; ++j){

		uint32_t local_index = (*coo_ptr)[j].row / WorkersCount;
		if (local_index >= job_size){
			#if LOGGING
            	fprintf(stderr, "ERROR in COO_to_CSR: Local row index out of bounds!\n");
			#endif
            goto cleanup;
        }
		// add a 1 for each nnz value of the coo matrix (scrolling
		// through rows) in the indptr[row index +1] array
		++ (csr_indptr->val[local_index + 1]);
	}
	
	// make the cumulative sum of elements in indptr
	for(uint32_t p=1; p < (csr_indptr)->length; ++p){
		csr_indptr->val[p] += (csr_indptr)->val[(p-1)];
	}
	
    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING in COO_to_CSR, printing indptr:\n");
        print_VECTOR_UINT(csr_indptr);
    #endif

	return EXIT_SUCCESS;

	cleanup:
	free((csr_indptr)->val);
    csr_indptr->val = NULL;

	return EXIT_FAILURE;
}


int master_init_mtx_vec(char** argv, COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, MATRIX_INFO* mtx_info, const int comm_size){
    // init of matrix and vector
    int ret_code=EXIT_FAILURE;

    #if LOGGING
		fprintf(log_ptr, "LOGGING master_init_mtx_vec: call for read_matrix_MTX(%s,...)\n", argv[1]);
	#endif
    ret_code = read_matrix_MTX_COO(argv[1], coo_ptr, mtx_info);
    if (ret_code != EXIT_SUCCESS) goto cleanup;

    if(mtx_info->row_dim < (uint32_t) comm_size)
    {
        #if LOGGING
        fprintf(log_ptr, "Too much processes for row size: mpi_proc = %d, row_size = %" PRIu32 "\n",
            comm_size, mtx_info->row_dim);
        #endif
        goto cleanup;
    }

    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING master_init_mtx_vec: printing read COO MTX:\n");
        print_COO_array(coo_ptr, mtx_info->nnz);
    #endif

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

    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING master_init_mtx_vec: printing random VECTOR:\n");
        print_VECTOR(vec_ptr);
    #endif

    ret_code = init_VEC(result_ptr, mtx_info->row_dim);
    if (ret_code != EXIT_SUCCESS) goto cleanup;

    return EXIT_SUCCESS;

    cleanup:
    free(*coo_ptr);
    free(vec_ptr->val);
    free(result_ptr->val);

    vec_ptr->val = NULL;
    result_ptr->val = NULL;
    *coo_ptr = NULL;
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
    return job_size;
}



int collective_scatter_mtx(MPI_Datatype* mpi_coo_entry, MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int rank, const int comm_size){
    int ret_code = EXIT_FAILURE;
    int *vcounts = NULL;
    int *vdispl = NULL;
    int buffer;
    uint32_t job_count = 0;
    double t_start=0;

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: started transmission of jobs\n");
    #endif

    
    uint32_t buf[2];
    if(rank == 0)
    {
        if (mtx_info->col_dim < 1 || mtx_info->row_dim < 1)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in collective_scatter_mtx, array length < 1\n");
            #endif
            return EXIT_FAILURE;
        }

        buf[0] = mtx_info->col_dim;
        buf[1] = mtx_info->row_dim;
    }

    // send vec_b length and result ptr length (=col_dim and =row_dim)
    // this allows to allocate necessary space for
    // further communications
    #if LOGGING
        fprintf(log_ptr,
        "LOGGING in collective_scatter_mtx: bcast for matrix dimensions\n");
    #endif
    
    #if PROFILING
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) t_start = MPI_Wtime();
    #endif
    ret_code = MPI_Bcast( buf,
                2,
                MPI_UINT32_T,
                0,
                MPI_COMM_WORLD);
    
    #if PROFILING
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) SAMPLE[run].Tcomm += MPI_Wtime() - t_start;
    #endif

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
            "ERROR in collective_scatter_mtx, bcast for vec_ptr->length and result_ptr->length failed\n");
        #endif
        goto cleanup;
    }

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: dimensions %" PRIu32 "x%" PRIu32 "\n",
            buf[0], buf[1]);
    #endif

    if (rank != 0)
    {
        mtx_info->col_dim = buf[0];
        mtx_info->row_dim = buf[1];
    }

    #if LOGGING
        if(rank == 0) sent_count+=comm_size-1;
        else ++recv_count;
    #endif

    if(rank != 0)
    {
        job_count = workers_job_size(rank, comm_size, mtx_info->row_dim);
        if(job_count <= 0)
        {
            #if LOGGING
                fprintf(log_ptr,
                "ERROR in collective_scatter_mtx: workers_job_size has returned <=0\n");
            #endif
            goto cleanup;
        }

        ret_code = init_VEC(vec_ptr, mtx_info->col_dim);
        if (ret_code != EXIT_SUCCESS)  goto cleanup;
        
        //init also result_ptr, size = to the local rows (job_count)
        ret_code = init_VEC(result_ptr, job_count);
        if (ret_code != EXIT_SUCCESS) goto cleanup;
    }


    if(rank == 0)
    {
        // check for int overflow over the max job size (worker rank 0)
        uint32_t size = workers_job_size(1, comm_size, mtx_info->row_dim);
        if ( INT_MAX < size || size <= 0 )
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in in collective_scatter_mtx: array count[] for the Scatterv routine\n"
                    "cannot hold this work size. Try to increase MPI processes numbers.\n"
                    "Work size: %" PRIu32 "\n", size);
            #endif
            return EXIT_FAILURE;
        }

        // variable count for scatterv (note: calloc so init to all zeroes)
        vcounts = (int*) calloc(comm_size, sizeof(int));
        if (IsPointerNull(vcounts) != EXIT_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in in collective_scatter_mtx: cannot allocate vcounts\n");
            #endif
            goto cleanup;
        }
        // displacement for scatterv (note: calloc so init to all zeroes)
        vdispl = (int*) calloc(comm_size, sizeof(int));
        if (IsPointerNull(vdispl) != EXIT_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in in collective_scatter_mtx: cannot allocate vdispl\n");
            #endif
            goto cleanup;
        }

        uint32_t total_nnz = mtx_info->nnz;
        uint32_t k=0;

        vcounts[0] = 0;
        vdispl[0]  = 0;

        int num_workers = comm_size - 1;

        for (int r = 1; r < comm_size; ++r)
        {
            // Poiché l'array è ordinato: Rank 1, poi Rank 2, poi Rank 3...
            // Controlliamo semplicemente se la riga corrente appartiene ancora a 'r'
            while (k < total_nnz)
            {
                // worker rank owner (+1 because now the rank is 1-indexed)
                int entry_owner = ((*coo_ptr)[k].row % num_workers) + 1;

                if (entry_owner == r)
                {
                    ++vcounts[r];
                    ++k;
                }
                else
                {
                    // because ordered, if not ==r it's owner comes next
                    break;
                }
            }
            vdispl[r] = vdispl[r-1] + vcounts[r-1]; // note for worker 0 displ is still 0!
        }
    }

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: scattering nz count per worker\n");
    #endif

    #if PROFILING
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) t_start = MPI_Wtime();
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

    #if PROFILING
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) SAMPLE[run].Tcomm += MPI_Wtime() - t_start;
    #endif

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in in collective_scatter_mtx: Scatterv reported an error\n");
        #endif
        ret_code = EXIT_FAILURE;
        goto cleanup;
    }

    #if LOGGING
        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: received number of nz entries to expect: %d\n", buffer);

        if(rank ==0) sent_count+=comm_size-1;
        else ++recv_count;

        fprintf(log_ptr,
            "LOGGING in collective_scatter_mtx: starting scatterv for mtx data\n");
    #endif

    // for rank 0 to store coo_ptr securely
    COO_ENTRY* tmp_ptr =NULL;
    COO_ENTRY dummy_coo;

    // worker rank should allocate mtx space
    if (rank !=0 )
    {
        mtx_info->nnz = buffer;

        (*coo_ptr) = (COO_ENTRY*) malloc(buffer * sizeof(COO_ENTRY));
        if( IsPointerNull(*coo_ptr) != EXIT_SUCCESS )
        {
            #if LOGGING
                fprintf(log_ptr, "ERROR in collective_scatter_mtx: cannot allocate coo matrix entries\n");
            #endif
            return EXIT_FAILURE;
	    }
    }
    else
    {
        tmp_ptr = *coo_ptr;
        *coo_ptr = &dummy_coo;
    }

    #if PROFILING
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) t_start = MPI_Wtime();
    #endif

    //scatterv send coo entries
    ret_code = MPI_Scatterv(tmp_ptr,
                vcounts,
                vdispl,
                *mpi_coo_entry,
                *coo_ptr,
                buffer,
                *mpi_coo_entry,
                0,
                MPI_COMM_WORLD);

    #if PROFILING
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank==0) SAMPLE[run].Tcomm += MPI_Wtime() - t_start;
    #endif

    if(rank ==0) *coo_ptr = tmp_ptr;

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

        if(rank ==0){ sent_count+=comm_size-1; }
        else { ++recv_count; }
    #endif

    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING collective_scatter_mtx: printing received coo entries:\n");
        print_COO_array(coo_ptr,mtx_info->nnz);
    #endif

    cleanup:
    free(vcounts);
    free(vdispl);
    if (ret_code != EXIT_FAILURE) return EXIT_SUCCESS;

    free((*coo_ptr));
    free(vec_ptr->val);
    free(result_ptr->val);
    *coo_ptr = NULL;
    return EXIT_FAILURE;
}


int cmp_uint32(const void* a, const void* b) {
    uint32_t A = *(const uint32_t*)a;
    uint32_t B = *(const uint32_t*)b;
    // Returns 1 if A > B, -1 if A < B, 0 otherwise
    return (A > B) - (A < B);
}


int vector_halo_list(COO_ENTRY** coo_ptr, const uint32_t nnz, VECTOR* vec_ptr, VECTOR* result_ptr) {
    int ret_code = EXIT_SUCCESS;
    uint32_t* temp_cols = NULL;
    VECTOR request_list;

    if (nnz > 0)
    {
        temp_cols = (uint32_t*)malloc(nnz * sizeof(uint32_t));
        if (IsPointerNull(temp_cols) != EXIT_SUCCESS) return EXIT_FAILURE;
    }

    // copy to the temp array
    for (uint32_t i = 0; i < nnz; ++i) {
        temp_cols[i] = (*coo_ptr)[i].col;
    }

    //sort the indices
    qsort(temp_cols, nnz, sizeof(uint32_t), cmp_uint32);

    uint32_t last_idx = 0;
    for (uint32_t i = 1; i < nnz; ++i) 
    {
        if (temp_cols[i] != temp_cols[last_idx]) 
        {
            last_idx++;
            temp_cols[last_idx] = temp_cols[i];
        }
    }

    uint32_t unique_count = last_idx + 1;

    if (init_VEC(&request_list, unique_count) != EXIT_SUCCESS) 
    {
        free(temp_cols);
        return EXIT_FAILURE;
    }

    for (uint32_t i = 0; i < unique_count; ++i) {
        request_list.val[i] = temp_cols[i];
    }


    ret_code = MPI_Send(
        &unique_count, 
        1, 
        MPI_UINT32_T, 
        0, 
        TAG_HALO_SIZE, 
        MPI_COMM_WORLD);

    ret_code = MPI_Send(
        request_list.val,
        unique_count,
        MPI_DOUBLE,
        0,
        TAG_HALO,
        MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS) 
        {ret_code = EXIT_FAILURE; goto cleanup;}

    // Keep track of order of data requested
    for (uint32_t i = 0; i < unique_count; ++i) {
        temp_cols[i] = request_list.val[i];
    }

    ret_code = MPI_Recv(request_list.val,
            request_list.length,
            MPI_DOUBLE, 
            0, 
            TAG_HALO,
            MPI_COMM_WORLD, 
            MPI_STATUS_IGNORE);

    if(ret_code != MPI_SUCCESS) 
        {ret_code = EXIT_FAILURE; goto cleanup;}

    if(ret_code != MPI_SUCCESS)
    {
        #if LOGGING
            fprintf(log_ptr,
                "ERROR in vector_halo_request: MPI_Send has returned an error\n");
        #endif
        return EXIT_FAILURE;
    }

    // Put data into vec_ptr
    for (uint32_t i = 0; i < unique_count; ++i) 
    {
        uint32_t index = temp_cols[i];
        vec_ptr->val[index] = request_list.val[i];
    }
   
    #if LOGGING
        sent_count+=2;
        recv_count+=1;
    #endif

    cleanup:
    free(temp_cols);
    free(request_list.val);
    if (ret_code != EXIT_FAILURE) return EXIT_SUCCESS;
    return EXIT_FAILURE;
}


int vector_halo_response(MATRIX_INFO *mtx_info, VECTOR* vec_ptr, const int comm_size) {
    VECTOR buffer;

    int ret_code = EXIT_SUCCESS;
    // Iterate through all workers (assuming ranks 1 to comm_size-1 are workers)
    for (int rank = 1; rank < comm_size; ++rank) 
    {
       ret_code =  MPI_Recv(&(buffer.length), 
                    1, 
                    MPI_UINT32_T, 
                    rank, 
                    TAG_HALO_SIZE, 
                    MPI_COMM_WORLD, 
                    MPI_STATUS_IGNORE);
        if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;

        if (buffer.length == 0) continue;

        if (init_VEC(&buffer, buffer.length) != EXIT_SUCCESS) return EXIT_FAILURE;

        ret_code = MPI_Recv(buffer.val,
            buffer.length,
            MPI_DOUBLE, 
            rank,
            TAG_HALO,
            MPI_COMM_WORLD, 
            MPI_STATUS_IGNORE);

        if(ret_code != MPI_SUCCESS) 
            {ret_code = EXIT_FAILURE; goto cleanup;}

        for (uint32_t i = 0; i < buffer.length; ++i) {
            uint32_t col = buffer.val[i];
            
            if (col < vec_ptr->length)
            {
                buffer.val[i] = vec_ptr->val[col];
            }
            else {ret_code = EXIT_FAILURE; goto cleanup;}
        }
    
        ret_code = MPI_Send(
                    buffer.val,
                    buffer.length, 
                    MPI_DOUBLE, 
                    rank, 
                    TAG_HALO, 
                    MPI_COMM_WORLD);

        if (ret_code != MPI_SUCCESS) {ret_code = EXIT_FAILURE; goto cleanup;}


        #if LOGGING
        sent_count+=1;
        recv_count+=2;
        #endif

        free(buffer.val);
        buffer.val = NULL;
    }

    cleanup:
    free(buffer.val);
    if (ret_code != EXIT_SUCCESS) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}



int master_RX_data(MATRIX_INFO* mtx_info, VECTOR* result_vec, const int comm_size){
    int ret_code = EXIT_SUCCESS;

    double t_start = 0;

    int WorkersCount = comm_size - 1;
    MPI_Request* requests = (MPI_Request*)malloc(WorkersCount * sizeof(MPI_Request));

    // Allocate an array of pointers to create the buffer (one pointer for each worker,
    // after we will allocate the job-sized buffer).
    double** recv_buffers = (double**)malloc(WorkersCount * sizeof(double*));

    // Set up MPI_Irecv for each worker rank, with the job size as the count
    // Store the request handlers in the correct array index (0-based index)

    for (int i = 0; i < WorkersCount; i++) {
        int rank = i + 1;
        uint32_t job_count = workers_job_size(rank, comm_size, mtx_info->row_dim);
        if (job_count <= 0)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data: workers_job_size has returned a value <=0 \n");
            #endif
            ret_code = EXIT_FAILURE;
            goto cleanup;
        }

        if (job_count > INT_MAX )
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data: job count too big for MPI counter variable (INT)\n");
            #endif
            ret_code = EXIT_FAILURE;
            goto cleanup;
        }

        // Allocate the buffer for the rank with the correct size
        recv_buffers[i] = (double*)malloc(job_count * sizeof(double));

        ret_code = MPI_Irecv(recv_buffers[i],
                    job_count,
                    MPI_DOUBLE,
                    rank,
                    TAG_SENDBACK,
                    MPI_COMM_WORLD,
                    &requests[i]);

        if (ret_code != MPI_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data: MPI_Irecv failed\n");
            #endif
            ret_code = EXIT_FAILURE;
            goto cleanup;
        }

        #if LOGGING
            fprintf(log_ptr, "LOGGING master_RX_data: worker %d has "
                "%" PRIu32 " jobs\n", i, job_count);
        #endif
    }

    int completed_count = 0;
    while (completed_count < WorkersCount) {

        int req_index;
        MPI_Status status;

        // Blocks until one of the request in the array completes,
        // one at a time is picked up.
        ret_code = MPI_Waitany(WorkersCount, requests, &req_index, &status);

        if (ret_code != MPI_SUCCESS)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data: MPI_Waitany failed\n");
            #endif
            ret_code = EXIT_FAILURE;
            goto cleanup;
        }
        #if LOGGING
            ++recv_count;
        #endif

        int worker_source = status.MPI_SOURCE;
        uint32_t job_count = workers_job_size(worker_source, comm_size, mtx_info->row_dim);
        if (job_count <= 0)
        {
            #if LOGGING
                fprintf(log_ptr,
                    "ERROR in master_RX_data: workers_job_size has returned a value <=0 \n");
            #endif
            ret_code = EXIT_FAILURE;
            goto cleanup;
        }
        // set rank index to 0-based
        --worker_source;

        // apply an offset to the row index equal to
        // the worker rank (0-indexed)
        uint32_t global_index = worker_source;

        for (uint32_t j = 0; j < job_count; j++)
        {


            if (global_index < result_vec->length) {
                result_vec->val[global_index] = recv_buffers[worker_source][j];
                global_index += WorkersCount;
            }
            else
            {
                #if LOGGING
                    fprintf(log_ptr,
                        "ERROR in master_RX_data: global_index bigger than result_vec length\n");
                #endif
                ret_code = EXIT_FAILURE;
                goto cleanup;
            }
        }
        ++completed_count;
    }

    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING master_RX_data: printing received result:\n");
        print_VECTOR(result_vec);
    #endif

    cleanup:
    free(requests);
    for (int k=0; k<WorkersCount; ++k) free(recv_buffers[k]);
    free(recv_buffers);

    if(ret_code != EXIT_FAILURE) return EXIT_SUCCESS;
    return ret_code;
}



int worker_TX_data(VECTOR* result_ptr){
    int ret_code = EXIT_FAILURE;

    // send the result vector (has count = length of job_count)
    #if LOGGING
        fprintf(log_ptr, "LOGGING worker_TX_data: Sending results to master\n");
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

    #if LOGGING && EXTENDED_LOGGING
        fprintf(log_ptr, "EXTENDED_LOGGING worker_TX_data, printing data to be transmitted:\n");
        print_VECTOR(result_ptr);
    #endif

    return EXIT_SUCCESS;
}