//#define _POSIX_C_SOURCE 199309L

#define ROUNDS=15 //number of rounds per execution of program

#include "Functions.h"


int main(int argc, char *argv[]) {

	int ROWS_DIM, COLS_DIM, NNZ;
	SCHEDULER scheduler;
	CSR_MATRIX *CSR_MATRIX_A;
	VECTOR *VEC_B, *RESULT_VEC;
	
    
	uint64_t *t0, *t1;

	if (argc != 5) {
		fprintf(stderr, "\nUsage: %s <path-to-mtx-file> <rand-vec-pattern> <num-of-threads> <scheduler>\n", argv[0]);
		fprintf(stderr, "\nrand-vec-pattern is one of:\n0=random for the full range of RAND_MIN and RAND_MAX.\n1=All ones.\n2=All zeroes\n");
		fprintf(stderr, "\nscheduler is one of:\n0=\n1=\n2=\n");
		return EXIT_FAILURE;
	}
	
	srand(time(0));

	scheduler=String_to_Enum(argv[4]);

	int thread_count = strtol(argv[3], NULL, 10);
	//INIT CSR MATRIX 
	CSR_MATRIX_A = read_matrix_MTX(argv[1], &ROWS_DIM, &COLS_DIM, &NNZ);

	//INIT CSR MATRIX B
	VEC_B = init_rand_VEC(ROWS_DIM, argv[2]);

	#if !LOGGING
		printf(",,,,\n"); //void line in CSV
		printf("MTX_file,Vec_pattern 0=rand 1=all ones 2=all zeroes,N threads,Scheduler\n"); //print csv "header"
		printf("%s,%s,%s,%s\n", argv[1], argv[2], argv[3], Enum_to_String(scheduler);
		printf("Rows number,Cols number,Non-Zero elements,\n");
		printf("%d,%d,%d,\n",ROWS_DIM,COLS_DIM,NNZ);
		printf(",,,,\n"); //void line in CSV
		printf(",,,,\n"); //void line in CSV
		printf(",Test round,Execution time [ns],\n");
	#endif

	#pragma omp parallel num_threads(thread_count)
	//cache warm up round, i need to execute it in parallel, but if threads then are not on the same cpu? 
	RESULT_VEC = CSR_matrix_and_VEC_mult(CSR_MATRIX_A,VEC_B);
	
	for(int i=0; i<ROUNDS; ++i){
		t0 = time_nano();

			RESULT_VEC = CSR_matrix_and_VEC_mult(CSR_MATRIX_A,VEC_B);
			
		t1 = time_nano();

		*t0 = *t1 - *t0;
		
		#if !LOGGING
		//print csv style output
		printf(",%d,%" PRIu64 ",\n", i, *t0);

		#endif
	}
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
