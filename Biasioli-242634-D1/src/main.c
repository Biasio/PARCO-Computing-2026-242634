//#define _POSIX_C_SOURCE 199309L

#define ROUNDS 30 //number of rounds per execution of program


#include "Functions.h"


int main(int argc, char *argv[]) {

// All shared scopes variables
	int ROWS_DIM, COLS_DIM, NNZ;
	CSR_MATRIX *CSR_MATRIX_A;
	VECTOR *VEC_B, *RESULT_VEC;

	if (argc != 4) {
		fprintf(stderr, "\nUsage: %s <path-to-mtx-file> <rand-vec-pattern> <max-num-of-threads>\n <perf_run>", argv[0]);
		fprintf(stderr, "\nrand-vec-pattern is one of:\n0=random for the full range of RAND_MIN and RAND_MAX.\n1=All ones.\n2=All zeroes\n");
		return EXIT_FAILURE;
	}
	
	srand(time(0));
		
	CSR_MATRIX_A = read_matrix_MTX(argv[1], &ROWS_DIM, &COLS_DIM, &NNZ);
	IsPointerNull(CSR_MATRIX_A);
	
	double SPARSITY = ((NNZ)/ ((double) ROWS_DIM * COLS_DIM)) *100;
	
	//INIT CSR MATRIX B
	VEC_B = init_rand_VEC(ROWS_DIM, argv[2]);

#if SERIAL_MODE == 1
	
///////////////////////// SERIAL_PROG /////////////////////////////////////
#if CSV_MODE == 1
	
		FILE *FILE_SERIAL = fopen("/home/alessandro.biasioli/PARCO-Computing-2026-242634/Biasioli-242634-D1/Data/data_serial.csv", "a");
			if (FILE_SERIAL == NULL) {
				fprintf(stderr,"\nERROR: Failed to open file ../Data/data_serial.csv\n");
			return 1;
			}

		fprintf(FILE_SERIAL, ",,,,\n"); //void line in CSV	
		fprintf(FILE_SERIAL, ",,,,\n"); //void line in CSV
		fprintf(FILE_SERIAL, "MTX_file,Vec_pattern 0=rand 1=all ones 2=all zeroes,Matrix banner,,\n"); //print csv "header"
		fprintf(FILE_SERIAL, "%s,%ld,%s,,\n", argv[1], strtol(argv[2],NULL,10),CSR_MATRIX_A->banner);
		fprintf(FILE_SERIAL, "Rows number,Cols number,Non-Zero elements,SPARSITY in percentage,\n");
		fprintf(FILE_SERIAL, "%d,%d,%d,%f,\n",ROWS_DIM,COLS_DIM,NNZ,SPARSITY);
		fprintf(FILE_SERIAL, ",,,,\n"); //void line in CSV
#endif

	double total_time_serial = 0.0;
	double TIMES_array[ROUNDS];
	
	for(int j=0; j<ROUNDS; ++j){

		//cache warm up round
		RESULT_VEC = CSR_matrix_and_VEC_mult_SERIAL(CSR_MATRIX_A, VEC_B);
#if CSV_MODE == 1
		double t0 = omp_get_wtime();
#endif
			RESULT_VEC = CSR_matrix_and_VEC_mult_SERIAL(CSR_MATRIX_A, VEC_B);

#if CSV_MODE == 1
		double t1 = omp_get_wtime();
		TIMES_array[j] = (t1 - t0) * 1000.0;
		total_time_serial += TIMES_array[j];
#endif
	}
#if CSV_MODE == 1
	double avg_time_serial = total_time_serial / ROUNDS;
	double percentile_val = percentile(TIMES_array, ROUNDS, 0.90);

	//print csv style output
	fprintf(FILE_SERIAL, ",Total wall time SERIAL [ms],%lf,,\n", total_time_serial);
	fprintf(FILE_SERIAL, ",Average of execution times [ms],%lf,90th percentile [ms],%lf\n", avg_time_serial, percentile_val);
	
	fclose(FILE_SERIAL);
#endif
///////////////////////// END_SERIAL_PROG /////////////////////////////////
#endif

#if PARALLEL_MODE == 1
///////////////////////// PARALLEL_PROG ///////////////////////////////////

	int thread_count_max = strtol(argv[3], NULL, 10); // long int strtol(const char *str, char **endptr, int base)

#if CSV_MODE == 1
		FILE *FILE_PARALLEL = fopen("/home/alessandro.biasioli/PARCO-Computing-2026-242634/Biasioli-242634-D1/Data/data_parallel.csv", "a");
			if (FILE_PARALLEL == NULL) {
				fprintf(stderr,"\nERROR: Failed to open file ../Data/data_serial.csv\n");
			return 1;
			}

		fprintf(FILE_PARALLEL, ",,,,\n"); //void line in CSV
		fprintf(FILE_PARALLEL, ",,,,\n"); //void line in CSV
		fprintf(FILE_PARALLEL, "MTX_file,Vec_pattern 0=rand 1=all ones 2=all zeroes,Matrix banner,Max threads count\n"); //print csv "header"
		fprintf(FILE_PARALLEL, "%s,%s,%s,%d,\n", argv[1], argv[2], CSR_MATRIX_A->banner, thread_count_max);
		fprintf(FILE_PARALLEL, "Rows number,Cols number,Non-Zero elements,SPARSITY in percentage,\n");
		fprintf(FILE_PARALLEL, "%d,%d,%d,%f,\n",ROWS_DIM,COLS_DIM,NNZ,SPARSITY);
		fprintf(FILE_PARALLEL, ",,,,\n"); //void line in CSV
#endif
	
	for(int c=0; c<4; ++c){  // cycle through schedulers

#if CSV_MODE == 1
		switch (c){
			case 0:
				omp_set_schedule(omp_sched_static,1);
				fprintf(FILE_PARALLEL, ",SCHEDULER:, static,,\n"); 
				break;
			case 1:
				omp_set_schedule(omp_sched_dynamic,1);
				fprintf(FILE_PARALLEL, ",SCHEDULER:, dynamic,,\n"); 
				break;
			case 2:
				omp_set_schedule(omp_sched_guided,1);
				fprintf(FILE_PARALLEL, ",SCHEDULER:, guided,,\n"); 
				break;
			default:
				omp_set_schedule(omp_sched_auto,1);
				fprintf(FILE_PARALLEL, ",SCHEDULER:, auto,,\n"); 
				break;
		}
#endif
	
		for(int k=1; k <= thread_count_max; k=k*2){ // cycle through thread counts
			// Sets threads count, scheduler and chunck size for OPENMP
			omp_set_num_threads(k);
			

			//cache warm up round
			RESULT_VEC = CSR_matrix_and_VEC_mult_OPENMP(CSR_MATRIX_A, VEC_B);
#if CSV_MODE == 1
			double total_time_parallel = 0.0;
			double TIMES_array[ROUNDS];
#endif	
			for(int i=0; i<ROUNDS; ++i){  	// cycle trhough rounds
#if CSV_MODE == 1		
				double t0 = omp_get_wtime();
#endif
					RESULT_VEC = CSR_matrix_and_VEC_mult_OPENMP(CSR_MATRIX_A, VEC_B);
#if CSV_MODE == 1					
				double t1 = omp_get_wtime();

				TIMES_array[i] = (t1 - t0) * 1000.0;
				total_time_parallel += TIMES_array[i];
#endif
			}
#if CSV_MODE == 1
			// compute some statistics
			double avg_time_parallel = total_time_parallel / ROUNDS;
			double avg_speedup = avg_time_serial / avg_time_parallel;
			double avg_efficiency = (avg_speedup / k) * 100;
			double percentile_val = percentile(TIMES_array, ROUNDS, 0.90);

	
			//print csv style output
			fprintf(FILE_PARALLEL, ",Thread count:, %d,,\n", k);
			fprintf(FILE_PARALLEL, ",Total wall time PARALLEL [ms],%lf,,\n", total_time_parallel);
			fprintf(FILE_PARALLEL, ",Average of execution times [ms],%lf,90th percentile [ms],%lf\n", avg_time_parallel, percentile_val);
			fprintf(FILE_PARALLEL, ",Average speedup,%lf,,\n", avg_speedup);
			fprintf(FILE_PARALLEL, ",Average efficiency,%lf,,\n", avg_efficiency);
#endif

		}
#if CSV_MODE == 1
		fprintf(FILE_PARALLEL, ",,,,\n"); //void line in CSV
#endif
	}
#if CSV_MODE == 1
	fclose(FILE_PARALLEL);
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
