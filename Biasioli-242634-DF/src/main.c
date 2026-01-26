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

	// Initialize MPI
	MPI_Init(&argc, &argv);
	int my_rank, comm_size;
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

	// check for arguments and comm_size
	Init_checks(&argc, &comm_size, &my_rank);

	// OpenMP Setup
	int thread_count = strtol(argv[2], NULL, 10); // long int strtol(const char *str, char **endptr, int base)
	omp_set_schedule(omp_sched_dynamic,1);
	omp_set_num_threads(thread_count);


// Variables that every rank should have
	MPI_Request request;
	CSR_MATRIX *CSR_MATRIX_A;
	VECTOR *VEC_B, *RESULT_VEC;

	if(my_rank == 0)
	{
	// read matrix and generate the vector. then distribute vector and matrix
	// entries to other processes, then wait for the results

	// init of matrix and vector
		CSR_MATRIX_A = read_matrix_MTX(argv[1]);
		IsPointerNull(CSR_MATRIX_A);
		VEC_B = init_rand_VEC((CSR_MATRIX_A->indptr_length -1), argv[2]);
		IsPointerNull(VEC_B);

		root_distribute(CSR_MATRIX_A, VEC_B, &comm_size, &my_rank, request);
	}
	else
	{
		// Wait for matrix and vector to be sent, after perform computation
	}

	// clean on exit
	clean_VECTOR(VEC_B);
	clean_VECTOR(RESULT_VEC);
	clean_CSR(CSR_MATRIX_A);
	MPI_Finalize();
	return 0;
}

