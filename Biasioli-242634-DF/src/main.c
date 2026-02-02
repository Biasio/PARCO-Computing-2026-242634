#include "Functions.h"
#include "MPI_functions.h"

#if LOGGING
    FILE* log_ptr; 
#endif

int main(int argc, char *argv[]) {

/////////////////// VARIABLES SETUP (all processes) ////////////
	int my_rank, comm_size;
	int ret_code = EXIT_SUCCESS;
	uint32_t job_count = 0;

	CSR_MATRIX csr_matrix_a;
	csr_matrix_a.banner=NULL;
	csr_matrix_a.indptr=NULL;
	csr_matrix_a.col_index=NULL;
	csr_matrix_a.val=NULL;

	VECTOR vec_b;
	vec_b.val = NULL;

	VECTOR result_vec;
	result_vec.val = NULL;

	CSR_ROW csr_row;
	csr_row.col_index=NULL;
	csr_row.val=NULL;

///////////// MPI Setup //////////////////
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
	

	#if LOGGING
		char filename[22];
		snprintf(filename, sizeof(filename), "../Data/rank_%d.log", my_rank);
		log_ptr = fopen(filename, "a");
		if (IsPointerNull(log_ptr) != EXIT_SUCCESS)
		{
			if(my_rank == 0) fprintf(stderr, "ERROR: cannot create log files");
			fflush(stderr);
			goto cleanup;
		}	
		setbuf(log_ptr, NULL);
		fprintf(log_ptr, "\n\n---------------------------------------------------------------\n");
		fprintf(log_ptr, "Rank %d: MPI initialized. Comm size = %d\n", my_rank, comm_size);
		fprintf(log_ptr, "Matrix file: %s\n", argv[1]);
		fprintf(log_ptr, "---------------------------------------------------------------\n");
	#endif

// environment check for correct arguments and comm_size
	#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for Init_checks\n");
	#endif
	ret_code = Init_checks(&argc, argv, comm_size, my_rank);
	if (ret_code != EXIT_SUCCESS) goto cleanup;

// master and workers mem init (alloc)
	if(my_rank == 0)
    {
        // init of matrix and vector
		#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for master_init_mtx_vec\n");
		#endif
		ret_code = master_init_mtx_vec(argv, &csr_matrix_a, &vec_b, &result_vec);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
    }

	// all ranks participate in the bcast for 
	// the distribution of the vector
	#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for Bcast_vector\n");
	#endif
	
	ret_code = Bcast_vector(&csr_row, &vec_b, &result_vec, my_rank, comm_size, &job_count);
	
	if (ret_code != EXIT_SUCCESS) goto cleanup;

	#if LOGGING
		fprintf(log_ptr, "LOGGING main: Rank %d, vector broadcast complete\n", my_rank);
	#endif

	// rank 0 distributes the rows of the mtx and receives results
	if (my_rank == 0)
	{
		#if LOGGING
			fprintf(log_ptr, "LOGGING main: call for master_mode\n");
		#endif
	 	ret_code = master_mode(&csr_matrix_a,
				&result_vec,
				comm_size);
				
		if (ret_code != EXIT_SUCCESS) goto cleanup;
		
		#if LOGGING
			fprintf(log_ptr, "Rank 0: Master mode complete\n");
		#endif
		ret_code = EXIT_SUCCESS;
	}
	else //ranks != 0 receive rows of the mtx computes and sendback results
	{
		#if LOGGING
			fprintf(log_ptr, "LOGGING main: call for worker_mode\n");
		#endif

		ret_code = worker_mode(&csr_row, &vec_b, &result_vec, comm_size, my_rank);
        if (ret_code != EXIT_SUCCESS) goto cleanup;
		
		#if LOGGING
			fprintf(log_ptr, "Rank %d: Worker mode complete\n", my_rank);
		#endif
		ret_code = EXIT_SUCCESS;
	}

	MPI_Barrier(MPI_COMM_WORLD);
cleanup:
	//clean on exit
	clean_VECTOR(&vec_b);
	clean_VECTOR(&result_vec);
	clean_CSR_MTX(&csr_matrix_a);
	clean_CSR_ROW(&csr_row);

	#if LOGGING
        fprintf(log_ptr, "\nRank %d: tot sent: %" PRIu64 ", tot recv: %" PRIu64 "\n", my_rank, sent_count, recv_count);
    #endif

	// if ret_code not SUCCESS Abort
	if(ret_code != EXIT_SUCCESS) 
	{
		#if LOGGING
			fprintf(log_ptr,
				"ERROR in main: a function call has returned an error\n");
		#endif
		fclose(log_ptr);
		MPI_Abort(MPI_COMM_WORLD,ret_code);
	}

	#if LOGGING
		fprintf(log_ptr,
			"LOGGING main: cleanup completed\n");
	#endif
	fclose(log_ptr);
	MPI_Finalize();
	return ret_code;
}