/*
#if CSV_MODE == 1
	#define ROUNDS 30 //number of rounds per execution of program
#endif

#if CSV_MODE == 0
	#define ROUNDS 1 //number of rounds per execution of program
#endif

#include "Functions.h"



int main(int argc, char *argv[]) {

	fflush(stdout);
	fflush(stderr);
// All shared scopes variables
	CSR_MATRIX *CSR_MATRIX_A;
	VECTOR *VEC_B, *RESULT_VEC;

	if (argc != 4) {
		fprintf(stderr, "\nUsage: %s <path-to-mtx-file> <rand-vec-pattern> <max-num-of-threads>\n <perf_run>", argv[0]);
		fprintf(stderr, "\nrand-vec-pattern is one of:\n0=random for the full range of RAND_MIN and RAND_MAX.\n1=All ones.\n2=All zeroes\n");
		return EXIT_FAILURE;
	}
	
	srand(time(0));
		
	CSR_MATRIX_A = read_matrix_MTX(argv[1]);
	IsPointerNull(CSR_MATRIX_A);

	// In this implementation FLOPS and MEMORY_ACCESS is the same for parallel and serial implementation, and are 2 for each nnz element
	double FLOPS = (CSR_MATRIX_A->nnz) * 2.0;
	int MEMORY_ACCESS = (CSR_MATRIX_A->indptr_length -1)*(sizeof(int)*3+sizeof(double)) + (CSR_MATRIX_A->nnz)*(sizeof(int)*2+sizeof(double)*2); //in Bytes B
	double ARITHMETIC_INTENSITY = FLOPS / MEMORY_ACCESS; // in FLOPS per Byte
	
	double SPARSITY = (((CSR_MATRIX_A->nnz))/ ((double) (CSR_MATRIX_A->indptr_length -1) * (CSR_MATRIX_A->col_length))) *100;

	
	//INIT CSR MATRIX B
	VEC_B = init_rand_VEC((CSR_MATRIX_A->indptr_length -1), argv[2]);

#if SERIAL_MODE == 1
	
///////////////////////// SERIAL_PROG /////////////////////////////////////
#if CSV_MODE == 1

		printf(",,,ARITHMETIC INTENSITY:,%lf,(common to serial and parallel),,,,\n", ARITHMETIC_INTENSITY);
		printf( ",,,,,,,,,\n"); //void line in CSV	
		printf( ",,,,,,,,,\n"); //void line in CSV
		printf( ",,,,SERIAL_EXECUTION,,,,,\n");
		printf( "MTX_file,Vec_pattern,Matrix banner,,,,,,,\n"); //print csv "header"
		printf( "%s,%ld,%s,,,,,,,\n", argv[1], strtol(argv[2],NULL,10),CSR_MATRIX_A->banner);
		printf( "Rows number,Cols number,Non-Zero elements,SPARSITY in percentage,,,,,,\n");
		printf( "%d,%d,%d,%f,,,,,,\n",(CSR_MATRIX_A->indptr_length -1),(CSR_MATRIX_A->col_length),(CSR_MATRIX_A->nnz),SPARSITY);

#endif

	double total_time_serial = 0.0;
	double TIMES_array[ROUNDS];
	
#if CSV_MODE == 1
	//cache warm up round
	RESULT_VEC = CSR_matrix_and_VEC_mult_SERIAL(CSR_MATRIX_A, VEC_B, NULL);
#endif
	
	for(int j=0; j<ROUNDS; ++j){

			RESULT_VEC = CSR_matrix_and_VEC_mult_SERIAL(CSR_MATRIX_A, VEC_B, &TIMES_array[j]);

#if CSV_MODE == 1
		total_time_serial += TIMES_array[j];
#endif
	}
#if CSV_MODE == 1
	total_time_serial = total_time_serial *1000.0;
	double avg_time_serial = total_time_serial/ ROUNDS;
	double percentile_val = percentile(TIMES_array, ROUNDS, 0.90);
	double GFLOPS = (FLOPS/avg_time_serial) / ((double) 1e6);
	double effective_bandwidth = (MEMORY_ACCESS/avg_time_serial) / ((double) 1e6);

	//print csv style output
	printf( "Total wall time SERIAL [ms],Average of execution times [ms],90th percentile [ms],GFLOPS [flops/s],Effective_bandwidth [GB/s],,,,,\n" );
	printf("%lf,%lf,%lf,%lf,%lf,,,,,",total_time_serial,avg_time_serial, percentile_val,GFLOPS,effective_bandwidth);

#endif
///////////////////////// END_SERIAL_PROG /////////////////////////////////
#endif

#if PARALLEL_MODE == 1
///////////////////////// PARALLEL_PROG ///////////////////////////////////

	int thread_count_max = strtol(argv[3], NULL, 10); // long int strtol(const char *str, char **endptr, int base)

#if CSV_MODE == 1

		printf( ",,,,,,,,,\n"); //void line in CSV
		printf( ",,,,,,,,,\n"); //void line in CSV
		printf( ",,,,PARALLEL_EXECUTION,,,,,\n");
		printf( "MTX_file,Vec_pattern 0=rand 1=all ones 2=all zeroes,Matrix banner,Max threads count,,,,,\n"); //print csv "header"
		printf( "%s,%s,%s,%d,,,,,,\n", argv[1], argv[2], CSR_MATRIX_A->banner, thread_count_max);
		printf( "Rows number,Cols number,Non-Zero elements,SPARSITY in percentage,,,,,,\n");
		printf( "%d,%d,%d,%f,,,,,,\n",(CSR_MATRIX_A->indptr_length -1),(CSR_MATRIX_A->col_length),(CSR_MATRIX_A->nnz),SPARSITY);

#endif

	
#if CSV_MODE == 1
	double MAX_avg_efficiency = 0.0;
		
	for(int c=0; c<4; ++c){  // cycle through schedulers


		switch (c){
			case 0:
				omp_set_schedule(omp_sched_static,1);
				printf( ",SCHEDULER:, static,,,,,,,\n"); 
				break;
			case 1:
				omp_set_schedule(omp_sched_dynamic,1);
				printf( ",SCHEDULER:, dynamic,,,,,,,\n"); 
				break;
			case 2:
				omp_set_schedule(omp_sched_guided,1);
				printf( ",SCHEDULER:, guided,,,,,,,\n"); 
				break;
			default:
				omp_set_schedule(omp_sched_auto,1);
				printf( ",SCHEDULER:, auto,,,,,,,\n"); 
				break;
		}
		
		printf( "Thread count,Total wall time PARALLEL [ms],Average of execution times [ms],90th percentile [ms],Average speedup,Average efficiency,GFLOPS in flops/s,Effective bandwidth [GB/s],,\n");

		for(int k=1; k <= thread_count_max; k=k*2){ // cycle through thread counts
			// Sets threads count, scheduler and chunck size for OPENMP
			omp_set_num_threads(k);
#endif			

#if CSV_MODE == 0
			omp_set_schedule(omp_sched_dynamic,1);
			omp_set_num_threads(thread_count_max);
#endif

#if CSV_MODE == 1
			//cache warm up round
			RESULT_VEC = CSR_matrix_and_VEC_mult_OPENMP(CSR_MATRIX_A, VEC_B, NULL);
#endif
			double total_time_parallel = 0.0;
			double TIMES_array[ROUNDS];

			for(int i=0; i<ROUNDS; ++i){  	// cycle trhough rounds
					RESULT_VEC = CSR_matrix_and_VEC_mult_OPENMP(CSR_MATRIX_A, VEC_B, &TIMES_array[i]);
#if CSV_MODE == 1					
				total_time_parallel += TIMES_array[i];
#endif
			}
#if CSV_MODE == 1
			// compute some statistics
			total_time_parallel = total_time_parallel *1000.0;
			double avg_time_parallel = total_time_parallel / ROUNDS; //in milliseconds
			double avg_speedup = avg_time_serial / avg_time_parallel;
			double avg_efficiency = (avg_speedup / k) * 100;
			double percentile_val = percentile(TIMES_array, ROUNDS, 0.90);
			
			double GFLOPS = (FLOPS/avg_time_parallel) / ((double) 1e6); //in FLOPS/s
			double effective_bandwidth = (MEMORY_ACCESS/avg_time_parallel) / ((double) 1e6); // GB/s
			
			if(MAX_avg_efficiency<avg_efficiency) MAX_avg_efficiency = avg_efficiency;
							
			printf( "%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,,\n", k, total_time_parallel, avg_time_parallel, percentile_val, avg_speedup,avg_efficiency, GFLOPS, effective_bandwidth);
		}

		printf( ",,,,,,,,,\n"); //void line in CSV

	}
	printf( "MAX efficiency,SPARSITY,,,,,,,,\n");
	printf( "%lf,%lf,,,,,,,,\n",MAX_avg_efficiency,SPARSITY);
	printf( ",,,,,,,,,\n"); //void line in CSV
#endif
///////////////////////// END_PARALLEL_PROG /////////////////////////	   
#endif



	//CLEAN ON EXIT
	#if LOGGING
	printf("\n\nCleaning memory....");
	#endif

	
	clean_CSR(CSR_MATRIX_A);
	clean_VECTOR(RESULT_VEC);
	clean_VECTOR(VEC_B);
	
	#if LOGGING
		printf("Done\n");
	#endif

	return 0;
}
*/
