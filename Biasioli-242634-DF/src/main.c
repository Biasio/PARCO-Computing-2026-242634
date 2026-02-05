#include "Functions.h"
#include "MPI_functions.h"
#include "Benchmark.h"

#if LOGGING
    FILE* log_ptr; 
#endif

double Tcomp = 0, Wtime = 0, Tsetup = 0; 
double t=0, Tgflops = 0;

int main(int argc, char *argv[]) {

/////////////////// VARIABLES SETUP (all processes) ////////////
	int my_rank=-1, comm_size=0;
	int ret_code = EXIT_SUCCESS;
	double t_start=0;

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
	MPI_Datatype mpi_coo_entry;

	#if LOGGING
		char filename[22];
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

// custom mpi datatype:
	if ( create_mpi_coo_type(&mpi_coo_entry) != EXIT_SUCCESS) 
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in main: cannot create MPI_coo_entry\n");
		#endif
		goto cleanup;
	}

// master and workers mem init (alloc)
	if(my_rank == 0)
    {
        // init of matrix and vector
		#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for master_init_mtx_vec\n");
		#endif
		ret_code = master_init_mtx_vec(argv, &COO_ptr, &VecB, &ResultVec, &MTX_info, comm_size);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
    }

// This ensures connection between ranks occured at least once before starting benchmark
// and that they are all in sync
MPI_Barrier(MPI_COMM_WORLD);

//START WALLTIME (master)
Wtime = MPI_Wtime();

	// all ranks participate in the bcast for 
	// the distribution of the vector
	#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for collective_Bcast_vector\n");
	#endif
	
	ret_code =  collective_Bcast_vector(&MTX_info, &VecB, &ResultVec, my_rank, comm_size);
	if (ret_code != EXIT_SUCCESS) goto cleanup;

	#if LOGGING
		fprintf(log_ptr, "LOGGING main: call for collective_scatter_mtx\n");
	#endif

	ret_code = collective_scatter_mtx(&mpi_coo_entry, &MTX_info, &COO_ptr, my_rank, comm_size);
	if (ret_code != EXIT_SUCCESS) goto cleanup;


	if (my_rank != 0)
	{
		t_start = MPI_Wtime();
		#if LOGGING
			fprintf(log_ptr, "LOGGING main: call for COO_to_CSR\n");
		#endif

		ret_code = COO_to_CSR(&MTX_info, &COO_ptr, &CSR_indptr, my_rank, comm_size);
		if (ret_code != EXIT_SUCCESS) goto cleanup;

		Tsetup += (MPI_Wtime() - t_start);

		#if OPENMP
			ret_code = Spmv_OPENMP
		#else
			ret_code = Spmv_SERIAL
		#endif
						(&MTX_info, 
						&COO_ptr, 
						&CSR_indptr, 
						&VecB, 
						&ResultVec, 
						&Tcomp);

		if (ret_code != EXIT_SUCCESS) goto cleanup;
		
		ret_code = worker_TX_data(&ResultVec);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
	}
	else //master rank
	{
		ret_code = master_RX_data(&MTX_info, &ResultVec, comm_size);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
	}

// Doesn't need a barrier since the time is computed for the master
// and the above master_RX_data exits only when master has finished receiving
Wtime = MPI_Wtime() - Wtime;

MPI_Barrier(MPI_COMM_WORLD);
	
	#if LOGGING
		fprintf(log_ptr, "LOGGING main: Roofline Measurements\n");
	#endif

//////////////// Roofline model measurements ///////////////////
if (my_rank !=0){
	for (int i=0; i< WARMUP_ROUNDS; ++i)
	{
		#if OPENMP
			ret_code = Spmv_OPENMP
		#else
			ret_code = Spmv_SERIAL
		#endif
						(&MTX_info, 
						&COO_ptr, 
						&CSR_indptr, 
						&VecB, 
						&ResultVec, 
						NULL);

		if (ret_code != EXIT_SUCCESS) goto cleanup;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING main:Finished warming up cache\n");
	#endif

	#if OPENMP
		ret_code = Spmv_OPENMP
	#else
		ret_code = Spmv_SERIAL
	#endif
					(&MTX_info, 
					&COO_ptr, 
					&CSR_indptr, 
					&VecB, 
					&ResultVec, 
					&t);

	if (ret_code != EXIT_SUCCESS) goto cleanup;
}

// Ensures no faster rank will terminate the program before all arriving here
	MPI_Barrier(MPI_COMM_WORLD); 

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
	}

	#if LOGGING
		fprintf(log_ptr,
			"LOGGING main: cleanup completed\n");
		fclose(log_ptr);
	#endif
	MPI_Finalize();
	return ret_code;
}