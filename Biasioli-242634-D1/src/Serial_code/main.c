#define _POSIX_C_SOURCE 200809L		// required for clock_gettime, struct timespec
#define _GNU_SOURCE					// required for random()

#include "Functions.h"


int main(int argc, char *argv[]) {

	int ROWS_DIM, COLS_DIM, NNZ;

	CSR_MATRIX *CSR_MATRIX_A;
	VECTOR *VEC_B, *RESULT_VEC;
	
    
	uint64_t *t0, *t1;

	if (argc != 3) {
		#if LOGGING
		fprintf(stderr, "\nUsage: %s <path-to-mtx-file> <rand-vec-pattern>\n \nNOTE:There are some mtx in the ../../MATRICES/ path, while for csv there's the ../../Data/ path\n\n rand-vec-pattern is one of: 0=random for the full range of RAND_MIN and RAND_MAX. 1=All ones. 2=All zeroes", argv[0]);
		#endif
		return EXIT_FAILURE;
	}

	srand(time(0));

	//INIT CSR MATRIX 
	CSR_MATRIX_A = read_matrix_MTX(argv[1], &ROWS_DIM, &COLS_DIM, &NNZ);

	//INIT CSR MATRIX B
	VEC_B = init_rand_VEC(ROWS_DIM, argv[2]);
	
	t0 = time_nano();

		RESULT_VEC = CSR_matrix_and_VEC_mult(CSR_MATRIX_A,VEC_B);
		
	t1 = time_nano();

	*t0 = *t1 - *t0;
	
	#if !LOGGING
	//print csv style output
	printf("%s,%s,%" PRIu64 "\n", argv[2], argv[1], *t0);

	#endif
	
	//CLEAN ON EXIT
	#if LOGGING
	printf("\n\nCleaning memory....");
	#endif
	
	clean_CSR(CSR_MATRIX_A);
	clean_VECTOR(RESULT_VEC);
	clean_VECTOR(VEC_B);
	free(t0);
	free(t1);
	
	#if LOGGING
		printf("Done\n");
	#endif

	return 0;
}
