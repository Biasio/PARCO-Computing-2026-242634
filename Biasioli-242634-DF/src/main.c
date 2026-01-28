#include "Functions.h"
#include "MPI_functions.h"

/*
Possible upgrades:
	1)root sends chunk size (per rank) instead of rows, in order to load balance and 
		reduce mpi overhead over data size
*/

int main(int argc, char *argv[]) {

/////////////////// VARIABLES SETUP (all processes) ////////////
	int my_rank, comm_size;
	int ret_code = EXIT_SUCCESS;

	CSR_MATRIX *CSR_MATRIX_A = NULL;
	VECTOR *VEC_B = NULL;
	VECTOR *RESULT_VEC = NULL;
	CSR_ROW* CSR_row = NULL;


///////////// MPI Setup //////////////////
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
	
// environment check for correct arguments and comm_size
	ret_code = Init_checks(&argc, argv[2], &comm_size, &my_rank);
	if (ret_code != EXIT_SUCCESS) goto cleanup;


// master and workers mem init (alloc)
	if(my_rank == 0)
    {
        // init of matrix and vector
		ret_code = root_init_mtx_vec(argv[1], CSR_MATRIX_A, VEC_B, RESULT_VEC);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
    } 
	else
	{
		ret_code = workers_init_mem(CSR_row, VEC_B, RESULT_VEC);
		if (ret_code!= EXIT_SUCCESS) goto cleanup;
	}

	// all ranks partiicipate in the bcast for 
	// the distribution of the vector
	ret_code = Bcast_vector(CSR_row, VEC_B, RESULT_VEC, &my_rank);
	if (ret_code != EXIT_SUCCESS) goto cleanup;

	// rank 0 distributes the rows of the mtx
	if (my_rank == 0)
	{
	 	ret_code = TX_matrix(CSR_MATRIX_A,
				VEC_B,
				&comm_size);
				
		if (ret_code != EXIT_SUCCESS) goto cleanup;
	}
	else	//ranks != 0 receive rows of the mtx
	{
		ret_code = RX_matrix(CSR_row, VEC_B, RESULT_VEC);

        if (ret_code != EXIT_SUCCESS) goto cleanup;


		
	}


cleanup:
	//clean on exit
	clean_VECTOR(VEC_B);
	clean_VECTOR(RESULT_VEC);
	clean_CSR(CSR_MATRIX_A);
	
	// if ret_code not SUCCESS Abort
	if(ret_code != EXIT_SUCCESS) MPI_Abort(MPI_COMM_WORLD,ret_code);
	
	MPI_Finalize();
	return ret_code;
}

