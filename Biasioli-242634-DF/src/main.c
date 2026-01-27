#include "Functions.h"
#include "MPI_functions.h"

/*
The communications of data is sent with different tags:
	0 for the results, 
	1 for row index,
	2 for column index of csr nz values,
	3 for data values of csr nz values 
*/

int main(int argc, char *argv[]) {

///////////// MPI Setup //////////////////
	MPI_Init(&argc, &argv);
	int my_rank, comm_size;
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
	int ret_code = SUCCESS;

	//check for correct arguments and comm_size
	ret_code = Init_checks(&argc, &comm_size, &my_rank);
	if (ret_code != SUCCESS) goto cleanup;

///////////// OpenMP Setup //////////////////
	int thread_count = strtol(argv[2], NULL, 10); // long int strtol(const char *str, char **endptr, int base)
	omp_set_schedule(omp_sched_dynamic,1);
	omp_set_num_threads(thread_count);

/////////////////// All processes VARIABLES SETUP ////////////

	MPI_Request request;
	CSR_MATRIX *CSR_MATRIX_A;
	VECTOR *VEC_B, *RESULT_VEC;

/////////////////// END OF VARIABLES SETUP //////////

// rank 0 reads the matrix and generate the vector 
	if(my_rank == 0)
    {
        // init of matrix and vector
            ret_code = read_matrix_MTX(argv[1], CSR_MATRIX_A);
			if (ret_code != SUCCESS) goto cleanup;

            ret_code = init_rand_VEC((CSR_MATRIX_A->indptr_length -1), 0, VEC_B);
			if (ret_code != SUCCESS) goto cleanup;
    }

	// distribute vector and matrix
	// entries to other processes, then wait for the results
	ret_code = data_distribute(CSR_MATRIX_A, VEC_B, &comm_size, &my_rank, request);
	if (ret_code != SUCCESS) goto cleanup;



cleanup:
	//clean on exit
	clean_VECTOR(VEC_B);
	clean_VECTOR(RESULT_VEC);
	clean_CSR(CSR_MATRIX_A);

	// if ret_code not SUCCESS Abort
	if(ret_code != SUCCESS) MPI_Abort(MPI_COMM_WORLD,ret_code);
	
	MPI_Finalize();
	return ret_code;
}

