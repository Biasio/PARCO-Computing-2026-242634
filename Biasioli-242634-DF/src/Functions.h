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
#include <limits.h>

#include "mmio.h"

// PREPROCESSOR COSTANTs

#ifndef LOGGING
	#define LOGGING 1
#endif

#ifndef EXTENDED_LOGGING
	#define EXTENDED_LOGGING 0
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

extern int NWorkers;

// CUSTOM DATA STRUCTUREs

typedef struct {
		uint32_t row_dim;
		uint32_t col_dim;
		uint32_t nnz;
} MATRIX_INFO;

typedef struct {
	uint32_t row;
	uint32_t col;
	double val;
} COO_ENTRY;

typedef struct {
	uint32_t length;
	double* val;
} VECTOR;

typedef struct {
	uint32_t length;
	uint32_t* val;
} VECTOR_UINT;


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

void print_VECTOR_UINT(VECTOR_UINT* ptr);

void print_COO_array(COO_ENTRY** coo_ptr, const uint32_t length);

int init_VEC_UINT (VECTOR_UINT* ptr, const uint32_t rows);

// parallel imlementation of SpMV
int Spmv_OPENMP(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR_UINT* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, double *t);

// serial imlementation of SpMV
int Spmv_SERIAL(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR_UINT* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, double *t);

int cmp_coo_by_rank(const void *a, const void *b);

int custom_mm_read_mtx_COO(char *fname, uint32_t *M, uint32_t *N, uint32_t *nz, COO_ENTRY **coo, MM_typecode *matcode);

int custom_mm_read_mtx_COO_data(FILE *f, uint32_t nz, COO_ENTRY** coo, MM_typecode matcode);

int read_matrix_MTX_COO(char* file_path, COO_ENTRY **coo, MATRIX_INFO* mtx_info);

// compare function for qsort in percentile function
int cmp_double(const void* a, const void* b);

// function to calculate the percentile of a series of double values
double percentile(const double* exec_time_array, int rounds, double percentile_val);


#endif
