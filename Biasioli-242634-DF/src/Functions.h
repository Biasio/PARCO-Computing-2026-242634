#ifndef FUNCTIONS_H
#define FUNCTIONS_H

// INCLUDED LIBRARIEs
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <omp.h>
#include <math.h>
#include <mpi.h>
#include <inttypes.h>

#include "mmio.h"

// PREPROCESSOR COSTANTs

#ifndef LOGGING
	#define LOGGING 1
#endif

#ifndef EXTENDEND_LOGGING
	#define EXTENDEND_LOGGING 0
#endif

#ifndef OPENMP
	#define OPENMP 1
#endif

#define SPACING_U "%-10" PRIu32 " "  //Define the spacing of printf for uin32_t elements 
#define SPACING_STRINGS "%-10s "  //Define the spacing of printf for string elements
#define SPACING_FLOAT "%-10.4f " //Define the spacing of printf for floats elements 

#define RAND_min 0  //min random range value (vector generator)
#define RAND_max 100  //max random range value (vector generator)


#ifndef MPI_SUCCESS
#define MPI_SUCCESS 0
#endif

#ifndef EXIT_SUCCESS
#define EXIT_SUCCESS 0
#endif

#ifndef EXIT_FAILURE
#define EXIT_FAILURE 1
#endif

#if LOGGING
	extern FILE* log_ptr;
#endif

// NOTE! 
//all relevant functions return an int, which is treated as
// a fatal ERROR if != SUCCESS.

// CUSTOM DATA STRUCTUREs

typedef struct csr_matrix { //struct for storing Compressed Sparse Row matrices
		uint32_t indptr_length; //=row size +1
		uint32_t col_dim;
		uint32_t nnz;
		char* banner;
		uint32_t* indptr;
		uint32_t* col_index;
		double* val;
} CSR_MATRIX;

typedef struct {
	uint32_t row;
	uint32_t col;
	double val;
} COO_ENTRY;

typedef struct {
	uint32_t length;
	double* val;
} VECTOR;

typedef struct csr_row { //struct for storing CSR matrices' rows
		uint32_t global_row;
        uint32_t nnz;
		uint32_t* col_index;
		double* val;
} CSR_ROW;

// FUNCTIONs PROTOTYPEs

// if ptr is NULL return EXIT_FAILURE, SUCCESS otherwise
int IsPointerNull(void* ptr);

// Initialize a vector struct of "rows" length (no data)
int init_VEC (VECTOR* ptr, const uint32_t rows);

// Initialize a vector with a pattern of data
// 0=random, 1=all ones, 2= all zeroes. 
// NOTE: the function will allocate the space for the vector 
int init_rand_VEC(VECTOR* ptr, const uint32_t rows, const char vec_pattern);

// print a vec struct
void print_VECTOR(VECTOR* ptr);

// destructor function for vector struct
void clean_VECTOR (VECTOR* ptr);

// destructor function for csr_matrix struct
void clean_CSR_MTX(CSR_MATRIX* ptr);	

// CSR ROW constructor
int init_CSR_ROW(CSR_ROW* csr_ptr, const uint32_t length);

// CSR ROW destructor
void clean_CSR_ROW(CSR_ROW* csr_ptr);

//print a csr row struct
void print_CSR_ROW(CSR_ROW* ptr);

//print a csr mtx struct
void print_CSR_matrix(CSR_MATRIX* ptr); 

// constructor function for csr_matrix structs
// (remember that indptr_length =row_count +1)!
int init_CSR_MATRIX (CSR_MATRIX* ptr, const uint32_t indptr_length, const uint32_t nnz, const uint32_t col_size); 

// parallel imlementation of SpMV 
int Spmv_OPENMP(CSR_ROW* csr_ptr, VECTOR* vec_ptr, double *t, VECTOR* result_ptr, const int comm_size);

// serial imlementation of SpMV 
int Spmv_SERIAL(CSR_ROW* csr_ptr, VECTOR* vec_ptr, double *t, VECTOR* result_ptr, const int comm_size);

// compare function for qsort, if rows are identical then 
// sort by column the coo entries. 
int cmp_coo_entries(const void *a, const void *b);

// Read and parse a market matrix file into a csr_matrix struct
int read_matrix_MTX(char* file_path, CSR_MATRIX* csr_ptr);

// compare function for qsort in percentile function
int cmp_double(const void* a, const void* b);

// function to calculate the percentile of a series of double values
double percentile(const double* exec_time_array, int rounds, double percentile_val);

#endif
