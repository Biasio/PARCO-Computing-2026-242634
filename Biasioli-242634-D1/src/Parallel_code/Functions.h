#ifndef FUNCTIONS_H
#define FUNCTIONS_H



// PREPROCESSOR COSTANTs

#define LOGGING 0 //ON=1 OFF=0
#define SPACING "%6d "  //Define the spacing (%*d) of printf for int elements 
#define SPACING_FLOAT "%10.7f " //Define the spacing (%*f) of printf for floats elements 

#define RAND_min 0  //min random range value
#define RAND_max 100  //max random range value


// INCLUDED LIBRARIEs
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>

#include "mmio.h"


// CUSTOM DATA STRUCTUREs

typedef struct csr_matrix { //struct for storing Compressed Sparse Row matrices
		int indptr_length; 
		int nnz;
		int col_length;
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

typedef enum{
	 none=0,
	 sch1=1,
	 sch2=2
} SCHEDULER;

// FUNCTIONs PROTOTYPEs

void IsPointerNull(void* ptr);									// check's if the pointer passed is a NULL pointer, in that

const char* Enum_to_String(enum SCHEDULER sched_enum);

enum SCHEDULER String_to_Enum(const char* string) ;

VECTOR* init_VEC (const int rows);

VECTOR* init_rand_VEC(const int rows, const char* vec_pattern);

void print_VEC(VECTOR* ptr);

void clean_VECTOR (VECTOR* ptr);

void clean_CSR (CSR_MATRIX* ptr);	// free memory of a dynamically allocated CSR_MATRIX STRUCT

void print_CSR_matrix(CSR_MATRIX* ptr); //print csr struct  matrix

CSR_MATRIX* init_CSR_MATRIX (const int indptr_length, const int nnz, const int col_length); //dynamically allocate a CSR struct, remember to count rows+1 elemnts in indptr_length!

VECTOR* CSR_matrix_and_VEC_mult(CSR_MATRIX* CSR_matrix, VECTOR* vec);

int cmp_coo_entries(const void *a, const void *b);

CSR_MATRIX* read_matrix_MTX(char* file_path, int* rows, int* cols, int* nzz);


// MEASUREMENTS FUNCTIONS

uint64_t* time_nano();

#endif
