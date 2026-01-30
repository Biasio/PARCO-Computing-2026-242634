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
	uint32_t job_count = 0;

	CSR_MATRIX *csr_matrix_a = NULL;
	VECTOR *vec_b = NULL;
	VECTOR *result_vec = NULL;
	CSR_ROW* csr_row = NULL;


///////////// MPI Setup //////////////////
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
	
// environment check for correct arguments and comm_size
	ret_code = Init_checks(&argc, argv[2], comm_size, my_rank);
	if (ret_code != EXIT_SUCCESS) goto cleanup;


// master and workers mem init (alloc)
	if(my_rank == 0)
    {
        // init of matrix and vector
		ret_code = master_init_mtx_vec(argv[1], csr_matrix_a, vec_b, result_vec);
		if (ret_code != EXIT_SUCCESS) goto cleanup;
    } 
	else
	{
		ret_code = workers_init_mem(csr_row, vec_b, result_vec);
		if (ret_code!= EXIT_SUCCESS) goto cleanup;
	}

	// all ranks participate in the bcast for 
	// the distribution of the vector
	ret_code = Bcast_vector(csr_row, vec_b, result_vec, my_rank, comm_size, &job_count);
	if (ret_code != EXIT_SUCCESS) goto cleanup;

	// rank 0 distributes the rows of the mtx
	if (my_rank == 0)
	{
	 	ret_code = master_mode(csr_matrix_a,
				result_vec,
				comm_size);
				
		if (ret_code != EXIT_SUCCESS) goto cleanup;

		// start sendback and wait for data
	}
	else	//ranks != 0 receive rows of the mtx
	{
		ret_code = worker_mode(csr_row, vec_b, result_vec, comm_size, my_rank);
        if (ret_code != EXIT_SUCCESS) goto cleanup;
	}


cleanup:
	//clean on exit
	clean_VECTOR(vec_b);
	clean_VECTOR(result_vec);
	clean_CSR_MTX(csr_matrix_a);
	clean_CSR_ROW(csr_row);

	// if ret_code not SUCCESS Abort
	if(ret_code != EXIT_SUCCESS) MPI_Abort(MPI_COMM_WORLD,ret_code);

	MPI_Finalize();
	return ret_code;
}