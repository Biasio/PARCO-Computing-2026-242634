#include "Benchmark.h"

double Tcomp, Wtime, Tsetup;
double t, Tgflops;
/*
void main_benchmark(){
    Tcomp = 0;
    Wtime = 0;
    Tsetup = 0;
    Tgflops = 0;
    t = 0;

//START WALLTIME (master)
Wtime = MPI_Wtime();

	// all ranks participate in the bcast for
	// the distribution of the vector
	#if LOGGING
		fprintf(log_ptr, "LOGGING main_benchmark: call for collective_Bcast_vector\n");
	#endif
	
	ret_code =  collective_Bcast_vector(&MTX_info, &VecB, &ResultVec, my_rank, comm_size);
	if (ret_code != EXIT_SUCCESS) goto cleanup;

	#if LOGGING
		fprintf(log_ptr, "LOGGING main_benchmark: call for collective_scatter_mtx\n");
	#endif

	ret_code = collective_scatter_mtx(&mpi_coo_entry, &MTX_info, &COO_ptr, my_rank, comm_size);
	if (ret_code != EXIT_SUCCESS) goto cleanup;


	if (my_rank != 0)
	{
		t_start = MPI_Wtime();
		#if LOGGING
			fprintf(log_ptr, "LOGGING main_benchmark: call for COO_to_CSR\n");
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
		fprintf(log_ptr, "LOGGING main_benchmark: Roofline Measurements\n");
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
		fprintf(log_ptr, "LOGGING main_benchmark:Finished warming up cache\n");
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
				"ERROR in main_benchmark: a function call has returned an error\n");
			fclose(log_ptr);
		#endif
		return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}
*/