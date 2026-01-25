#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#ifndef CSV_MODE
	#define CSV_MODE 1
#endif

// PREPROCESSOR COSTANTs

#define LOGGING 0 //ON=1 OFF=0
#define SPACING "%6d "  //Define the spacing (%*d) of printf for int elements 
#define SPACING_FLOAT "%10.7f " //Define the spacing (%*f) of printf for floats elements 

#define RAND_min 0  //min random range value (vector generator)
#define RAND_max 100  //max random range value (vector generator)


// INCLUDED LIBRARIEs
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <omp.h>
#include <math.h>
#include <mpi.h>

#include "mmio.h"


// CUSTOM DATA STRUCTUREs

typedef struct csr_matrix { //struct for storing Compressed Sparse Row matrices
		int indptr_length; 
		int nnz;
		int col_length;
		char* banner;
		int* indptr;
		int* col_index;
		double* val;
} CSR_MATRIX;

typedef struct {
	int row;
	int col;
	double val;
} COO_ENTRY;

typedef struct {
	int length;
	double* val;
} VECTOR;

// FUNCTIONs PROTOTYPEs

// Init checks for program start
void Init_checks(int* arg_num, int* comm_count, int* rank);

// check's if the pointer passed is a NULL pointer, in that case exit program
void IsPointerNull(void* ptr);

VECTOR* init_VEC (const int rows);

VECTOR* init_rand_VEC(const int rows, const char* vec_pattern);

void print_VEC(VECTOR* ptr);

void clean_VECTOR (VECTOR* ptr);

// free memory of a dynamically allocated CSR_MATRIX STRUCT
void clean_CSR (CSR_MATRIX* ptr);	

//print csr struct  matrix
void print_CSR_matrix(CSR_MATRIX* ptr); 

//dynamically allocate a CSR struct, remember to count rows+1 elemnts in indptr_length!
CSR_MATRIX* init_CSR_MATRIX (const int indptr_length, const int nnz, const int col_length); 

VECTOR* CSR_matrix_and_VEC_mult_SERIAL(CSR_MATRIX* CSR_matrix, VECTOR* vec, double* t);

VECTOR* CSR_matrix_and_VEC_mult_OPENMP(CSR_MATRIX* CSR_matrix, VECTOR* vec, double* t);

int cmp_coo_entries(const void *a, const void *b);

CSR_MATRIX* read_matrix_MTX(char* file_path);

int cmp_double(const void* a, const void* b);

double percentile(const double* exec_time_array, int rounds, double percentile_val);

#endif
