
#include "MPI_functions.h"


int Init_checks(int* arg_num, char *argv, int* comm_count, int* rank){
		// check for comm size
	if(*comm_count<2)
	{
		if(*rank == 0)
		{
			fprintf(stderr,
				"ERROR: launch mpiexec with at least 2 processes!\n");
		}
        return EXIT_FAILURE;
	}

	//check for program arguments
	if (*arg_num != 2)
	{
		if(*rank == 0)
		{
			fprintf(stderr,
				"\nUsage: Program <path-to-mtx-file> <max-num-of-threads>\n>");
		}
        return EXIT_FAILURE;
	}

    ///////////// OpenMP Setup //////////////////
	long int thread_count = strtol(argv, NULL, 10);

	if(omp_get_max_threads() < thread_count)
	{
        if(*rank == 0)
        {
            fprintf(stderr,
                "ERROR: thread count is too big, the machine is capable of: %d\n", omp_get_max_threads());
        }
        return EXIT_FAILURE;

	}
	omp_set_schedule(omp_sched_dynamic,1);
	omp_set_num_threads(thread_count);

	return EXIT_SUCCESS;
}


int root_init_mtx_vec(char* arg, CSR_MATRIX* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr){
    // init of matrix and vector
    int ret_code=EXIT_SUCCESS;

    ret_code = read_matrix_MTX(arg, csr_ptr);
    if (ret_code != EXIT_SUCCESS) return ret_code;

    ret_code = init_rand_VEC(
                csr_ptr->col_dim, 
                0,
                vec_ptr);
    if (ret_code != EXIT_SUCCESS){
        clean_CSR(csr_ptr);
        return ret_code;
    }

    ret_code = init_VEC((csr_ptr->indptr_length -1), result_ptr);
    if (ret_code != EXIT_SUCCESS){
        clean_CSR(csr_ptr);
        clean_VECTOR(vec_ptr);
        return ret_code;
    }

    return ret_code;
}


int workers_init_mem(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr){

    vec_ptr = (VECTOR*) malloc(sizeof(VECTOR));
    if (IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;

    result_ptr = (VECTOR*) malloc(sizeof(VECTOR));
    if (IsPointerNull(result_ptr) != EXIT_SUCCESS){
        free(vec_ptr);
        return EXIT_FAILURE;
    }

    csr_ptr = (CSR_ROW*) malloc(sizeof(CSR_ROW));
    if (IsPointerNull(vec_ptr) != EXIT_SUCCESS){
        free(vec_ptr);
        free(result_ptr);
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}


int Bcast_vector(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr, int *rank){
    int ret_code = EXIT_SUCCESS;

    // send vec_b length this allows to allocate necessary space for 
    // further communications
    // NOTE: only rank 0 sends other receives in a same named buffer variable (local to the ranks).
    ret_code = MPI_Bcast( &(vec_ptr->length),
                1,
                MPI_UINT32_T,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;  

    // send result_vec length this allows to allocate necessary space for 
    // further communications
    // NOTE: only rank 0 sends other receives in a same named buffer variable (local to the ranks).
    ret_code = MPI_Bcast( &(result_ptr->length),
                1,
                MPI_UINT32_T,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;  

    if(rank != 0)
    {
        // ranks different from 0 
        // have to allocate the space necessary 
        // for receiving vector data and for result vec
        vec_ptr->val=(double*) malloc((vec_ptr->length) * sizeof(double));
        if (IsPointerNull(vec_ptr->val) != EXIT_SUCCESS) return EXIT_FAILURE;
        
        result_ptr->val=(double*) malloc((result_ptr->length) * sizeof(double));
        if (IsPointerNull(result_ptr->val) != EXIT_SUCCESS)
        {
            free(vec_ptr->val);
            return EXIT_FAILURE;
        }
        csr_ptr->col_index=(uint32_t*) malloc((vec_ptr->length) * sizeof(uint32_t));
        if (IsPointerNull(csr_ptr->col_index) != EXIT_SUCCESS)
        {
            free(vec_ptr->val);
            free(result_ptr->val);
            return EXIT_FAILURE;
        }
        
        csr_ptr->val=(double*) malloc((vec_ptr->length) * sizeof(double));
        if (IsPointerNull(csr_ptr->val) != EXIT_SUCCESS)
        {
            free(vec_ptr->val);
            free(result_ptr->val);
            free(csr_ptr->col_index);
            return EXIT_FAILURE;
        }

    }

    // send vector data values as bcast
    // NOTE: only rank 0 sends, others receive in a same
    // named buffer variable (local to the ranks).
    ret_code = MPI_Bcast( (vec_ptr->val),
                (vec_ptr->length),
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD);

    if(ret_code != MPI_SUCCESS){
        clean_VECTOR(vec_ptr);
        clean_VECTOR(result_ptr);
        return EXIT_FAILURE;
    }

    return ret_code;
}


int TX_matrix(CSR_MATRIX *csr_matrix_a, VECTOR* vec_b, int *comm_size){

    MPI_Request request;
    int ret_code = EXIT_SUCCESS;
    char dummy = 0;

    // Rank 0 sends matrix entries in a 1D partioning
    // cyclic manner by rows.

    //cycle through rows (indptr_length-1)
    for(uint32_t i=0; i < (csr_matrix_a->indptr_length -1); ++i)
    {
        // cycle through ranks in comm_size -1 (rank 0
        // is the master not a worker) and 
        // add 1 to avoid dest_rank = 0.
        int dest_rank = i % (*comm_size - 1) + 1;
    
        // calculate nnz for the i-indexed row
        uint32_t nz_row = csr_matrix_a->indptr[(i+1)] - csr_matrix_a->indptr[i];
        uint32_t nz_offset = csr_matrix_a->indptr[i];

        //If there's at least a non zero element in this row
        if( nz_row > 0 )
        {
            // cycles through nz objects of the vector
            bool valid = false;

            //PARALLELIZE THIS LOOP AND make valid variable ORed across threads
            #pragma omp parallel for reduction(||:valid)
            for(uint32_t k=0; k < nz_row; ++k){
                // this next if, skips remaining checks work if valid is already true.
                // Cannot break because in an omp for, and iterations number must 
                // be deterministic.
                if (valid) continue; 
                if ( vec_b->val[ csr_matrix_a->col_index[nz_offset + k] ] != (double) 0 )
                {
                    valid=true;
                }
            }
            // if there is at least a nz value matching the row of the matrix in the vector, 
            // start transmittinng the rows or otherwise skip the transmission.
            if(valid)
            {
                // send global row index
                ret_code = MPI_Isend(&i,
                            1,
                            MPI_UINT32_T,
                            dest_rank,
                            TAG_DATA_ROW_INDEX,
                            MPI_COMM_WORLD, 
                            &request);

                if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;

                ret_code = MPI_Isend(&nz_row,
                            1,
                            MPI_UINT32_T,
                            dest_rank,
                            TAG_DATA_NZ_COUNT,
                            MPI_COMM_WORLD, 
                            &request);
                
                if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;

                // send global col index for the
                // current row
                ret_code = MPI_Isend(&(csr_matrix_a->col_index[nz_offset]),
                            nz_row,
                            MPI_UINT32_T,
                            dest_rank,
                            TAG_DATA_COL_INDEX,
                            MPI_COMM_WORLD, 
                            &request);

                if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;

                // send val for the current nz
                // in the row
                ret_code = MPI_Isend(&(csr_matrix_a->val[nz_offset]),
                            nz_row,
                            MPI_DOUBLE,
                            dest_rank,
                            TAG_DATA_NZ_VALUE,
                            MPI_COMM_WORLD, 
                            &request);
                
                if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;
            }
        }
        // signal to start a compute cycle (end of row transmission)

        ret_code = MPI_Isend(&dummy, 
            0,
            MPI_CHAR,
            dest_rank,
            TAG_COMPUTE,
            MPI_COMM_WORLD,
            &request);

        if(ret_code != MPI_SUCCESS) return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}


int RX_matrix(CSR_ROW* csr_ptr, VECTOR* vec_ptr, VECTOR* result_ptr){
    int ret_code = EXIT_SUCCESS;
    MPI_Status status;
    static uint32_t i=0;
	char dummy;

    do
    {
        // check the arriving message, without mark it as viewed.
        // If no message is arriving it blocks execution till one arrives.
        ret_code = MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        if (ret_code != MPI_SUCCESS) return ret_code; 

        switch (status.MPI_TAG)
        {
            case TAG_DATA_ROW_INDEX:
                MPI_Recv(&(csr_ptr->global_row), 
                    1,
                    MPI_UINT32_T,
                    0,
                    TAG_DATA_ROW_INDEX,
                    MPI_COMM_WORLD,
                    MPI_STATUS_IGNORE);

                break;

            case TAG_DATA_NZ_COUNT:
                 MPI_Recv(&(csr_ptr->nnz), 
                    1,
                    MPI_UINT32_T,
                    0,
                    TAG_DATA_ROW_INDEX,
                    MPI_COMM_WORLD,
                    MPI_STATUS_IGNORE);

                break;
                
            case TAG_DATA_COL_INDEX:
                if(i >= vec_ptr->length) return EXIT_FAILURE;
                MPI_Recv(&(csr_ptr->col_index[i]),
                            csr_ptr->nnz,
                            MPI_UINT32_T,
                            0,
                            TAG_DATA_COL_INDEX,
                            MPI_COMM_WORLD, 
                            MPI_STATUS_IGNORE);
                
            case TAG_DATA_NZ_VALUE:
                ++i;
                break;
                
            case TAG_COMPUTE:
                // consume the message
                ret_code = MPI_Recv(&dummy,
                            0,
                            MPI_CHAR,
                            0,
                            TAG_COMPUTE, 
                            MPI_COMM_WORLD, 
                            MPI_STATUS_IGNORE);

                if (ret_code != MPI_SUCCESS) return ret_code; 
                // start computing spmv
                
                break;
                
            case TAG_SENDBACK:
                break;
                
            case TAG_END:
                break;

            default:
                break;
        }
    } 
    while (status.MPI_TAG != TAG_END);

    return EXIT_SUCCESS;
}


/// da implementare costruttore e distruttore csr_row.
//              cleanup goto in ogni funzione con tutte le variabili allocate in quella funzione.