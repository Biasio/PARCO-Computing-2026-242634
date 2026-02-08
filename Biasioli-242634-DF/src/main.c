#include "Functions.h"
#include "MPI_functions.h"
#include "Benchmark.h"


int main(int argc, char *argv[]) {

/////////////////// VARIABLES SETUP (all processes) ////////////
	int my_rank=-1, comm_size=0;
	int ret_code = EXIT_SUCCESS;

	MATRIX_INFO MTX_info;

	VECTOR VecB;
	VecB.val = NULL;

	VECTOR ResultVec;
	ResultVec.val = NULL;

	VECTOR_UINT CSR_indptr;
	CSR_indptr.val = NULL;

	COO_ENTRY *COO_ptr = NULL;

///////////// MPI Setup //////////////////
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
	MPI_Datatype mpi_coo_entry = MPI_DATATYPE_NULL;

	#if LOGGING
		char filename[30];
		snprintf(filename, sizeof(filename), "../Data/logs/rank_%d.log", my_rank);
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


// open csv file stream	
	if(my_rank==0)
	{
		csv_ptr = fopen(argv[3], "a");
		if (IsPointerNull(csv_ptr) != EXIT_SUCCESS)
		{
			if(my_rank == 0) fprintf(stderr, "ERROR: cannot open csv file");
			fflush(stderr);
			goto cleanup;
		}
	}
	



// custom mpi datatype:
	if ( create_mpi_coo_type(&mpi_coo_entry) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in main: cannot create MPI_coo_entry\n");
		#endif
		goto cleanup;
	}



// master data init
	if(my_rank == 0)
    {
        // init of matrix and vector
		#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for master_init_mtx_vec\n");
		#endif
		ret_code = master_init_mtx_vec(argv, &COO_ptr, &VecB, &ResultVec, &MTX_info, comm_size);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
    }

	/////////////////////// BENCHMARK //////////////////////////

// This ensures connection between ranks occured at least once before starting benchmark
// and that they are all in sync
MPI_Barrier(MPI_COMM_WORLD);

	ret_code = main_benchmark(&COO_ptr, &VecB, &ResultVec, &CSR_indptr, &MTX_info, my_rank, comm_size, &mpi_coo_entry);
	if (ret_code != EXIT_SUCCESS) 
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in main: main_benchmark has returned an error\n");
		#endif
		goto cleanup;
	}
	/////////////////////// END OF BENCHMARK //////////////////////////

	if(my_rank == 0)
	{
		ret_code = compute_and_save_metrics(
				&MTX_info, &VecB, &ResultVec, my_rank, comm_size, argv);
		if (ret_code != EXIT_SUCCESS) 
		{
			#if LOGGING
				fprintf(log_ptr, "ERROR in main: cannot create MPI_coo_entry\n");
			#endif
			goto cleanup;
		}
	}
	

	MPI_Barrier(MPI_COMM_WORLD);
// Ensures no faster rank will terminate the program before all arriving here

	cleanup:
	//clean on exit
	MPI_Type_free(&mpi_coo_entry);
	free(VecB.val);
	free(ResultVec.val);
	free(CSR_indptr.val);
	free(COO_ptr);

	#if LOGGING
        fprintf(log_ptr, "\nRank %d: tot sent: %" PRIu64 ", tot recv: %" PRIu64 "\n", my_rank, sent_count, recv_count);
    #endif

	// if ret_code not SUCCESS Abort
	if(ret_code != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr,
				"ERROR in main: a function call has returned an error\n");
			fclose(log_ptr);
		#endif
		MPI_Abort(MPI_COMM_WORLD,ret_code);
		return 1;
	}

	#if LOGGING
		fprintf(log_ptr,
			"LOGGING main: cleanup completed\n");
		fclose(log_ptr);
	#endif
	MPI_Finalize();
	return 0;
}