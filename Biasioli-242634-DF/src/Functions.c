
#include "Functions.h"


int IsPointerNull (void* ptr) {
	if(ptr==NULL)		 
	{
		#if LOGGING
		printf("Error! pointer is NULL.\n");
		#endif
		return EXIT_FAILURE;
	}
	return SUCCESS;
}

int init_VEC (const int rows, VECTOR* ptr){
	ptr = malloc(sizeof(VECTOR));

	if(IsPointerNull(ptr) == SUCCESS)
	{
		ptr->length=rows;
		ptr->val=(double*)malloc(rows*(sizeof(double)));
		return IsPointerNull(ptr->val);
	}
	return IsPointerNull(ptr);
}

int init_rand_VEC(const int rows, const char* vec_pattern, VECTOR* ptr){

	if (init_VEC(rows, ptr) != SUCCESS){
		return EXIT_FAILURE;
	}

	#if LOGGING
	printf("\nGenerating a random vector...\n");
	#endif

	for (int i=0; i<rows; ++i)
	{
		if(*vec_pattern=='0')
		{
			ptr->val[i] = ( (double)rand() / (double) RAND_MAX ) * (RAND_max - RAND_min) + RAND_min;
		} 
		else if(*vec_pattern=='1')
		{
			ptr->val[i] = (double) 1;
		} 
		else if(*vec_pattern=='2')
		{
			ptr->val[i] = (double) 0;	
		} 
		else 
		{
			#if LOGGING
				printf("\nERROR in init_rand_VEC: unrecognized parameter for vec_pattern\n");
			#endif
			return EXIT_FAILURE;
		}
		
		#if LOGGING
		printf(SPACING_FLOAT, ptr->val[i]);
		printf("\n");
		#endif
	}
	#if LOGGING
	printf("\n...Done\n");
	#endif
	return SUCCESS;
}


void print_VEC(VECTOR* ptr){

	if(ptr){
		for (int i=0; i<ptr->length; ++i){
				printf(SPACING_FLOAT, ptr->val[i]);
			printf("\n");
		}
	}
	else
	{
		printf("WARNING: print_VEC has received a NULL pointer\n");
	}
	
	return;
}

void clean_VECTOR (VECTOR* ptr){
	
	free(ptr->val);
	free(ptr);
	return;
}

void clean_CSR (CSR_MATRIX* ptr){

	free(ptr->banner);
	free(ptr->indptr);
	free(ptr->col_index);
	free(ptr->val);
	free(ptr);

	return;
}

void print_CSR_matrix(CSR_MATRIX* ptr){

	if(ptr){
		printf("\nNon Zero values count: %d\n", ptr->nnz);
		//print first array
		printf("\nindPtr :");
		
		for (int i=0; i< (ptr->indptr_length); ++i){
			printf(SPACING, (ptr->indptr[i]) );
		}
		printf("\nindCol :");
		for (int j=0; j< (ptr->nnz); ++j){
				printf(SPACING, (ptr->col_index[j]) );
			}
		printf("\nValues :");
		for (int k=0; k< (ptr->nnz); ++k){
			printf(SPACING_FLOAT, (ptr->val[k]) );
		}
	}
	return;
}

int init_CSR_MATRIX (const int indptr_length, const int nnz, CSR_MATRIX* ptr){
	
	ptr = malloc(sizeof(CSR_MATRIX));

	if(IsPointerNull(ptr) != SUCCESS) return EXIT_FAILURE;

	//allocate indptr array
	if(indptr_length > 0){
		ptr->indptr = (int*)malloc(indptr_length*(sizeof(int))); 
		if(IsPointerNull(ptr->indptr) != SUCCESS) return EXIT_FAILURE;
	}
	//allocate col_index array
	if(nnz>0){
		ptr->col_index = (int*)malloc(nnz*(sizeof(int))); 
		if(IsPointerNull(ptr->col_index) != SUCCESS) return EXIT_FAILURE;

		//allocate val array
		ptr->val = (double*)malloc(nnz*(sizeof(double))); 
		if(IsPointerNull(ptr->val) != SUCCESS) return EXIT_FAILURE;
	}
	
	// assign other struct var values
	ptr->indptr_length=indptr_length;
	ptr->nnz=nnz;
	
	//init the indptr array to 0
	for(int i=0; i<indptr_length; ++i){
		ptr->indptr[i]=0;
	}
	return SUCCESS;
}


int CSR_matrix_and_VEC_mult_SERIAL(CSR_MATRIX* CSR_matrix, VECTOR* vec, double* t, VECTOR* result_vec){

	if ( IsPointerNull(CSR_matrix) != SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec) != SUCCESS) return EXIT_FAILURE;
	
	if ( init_VEC(CSR_matrix->indptr_length -1, result_vec) != SUCCESS){
		return EXIT_FAILURE;
	}

	#if CSV_MODE == 1
		double t0 = omp_get_wtime();
	#endif

	for(int i=0; i < (CSR_matrix->indptr_length -1); ++i){ //i is always the current row index (CSR) we need for calculating
		
		double temp_acc = 0.0;
		//loop until there's at least a non zero elements in this row (or don't even loop if any)
		for(int k = CSR_matrix->indptr[i] ; k < CSR_matrix->indptr[(i+1)]; ++k){ 
			temp_acc += ( vec->val[ CSR_matrix->col_index[k] ] ) * (CSR_matrix->val[k]);
		}
		result_vec->val[i] = temp_acc;
	}
	
	#if CSV_MODE == 1
		double t1 = omp_get_wtime();
		if (t!=NULL) *t = t1 - t0;
	#endif

	
	#if LOGGING
		printf("\nMultiplying the CSR matrix with a vector and printing the resulting vector...\n");
		print_VEC(result_vec);
		printf("\n...Done\n");
	#endif
	
	return SUCCESS;
}



int CSR_matrix_and_VEC_mult_OPENMP(CSR_MATRIX* CSR_matrix, VECTOR* vec, double *t, VECTOR* result_vec){

	if ( IsPointerNull(CSR_matrix) != SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec) != SUCCESS) return EXIT_FAILURE;

	if ( init_VEC(CSR_matrix->indptr_length -1, result_vec)  != SUCCESS) return EXIT_FAILURE;

	#if CSV_MODE == 1
		double t0 = omp_get_wtime();
	#endif
/////////////////////////////////////FORK_THREADs///////////////////////////////////////////////////

	#pragma omp parallel for
	for(int i=0; i < (CSR_matrix->indptr_length -1); ++i){ 
		// the for loop has index, start and end as integer, and the counter is only modified 
		// inside the for fields... So it's compatible with for parallel parallelization.
		double temp_acc = 0.0; 
		// accumulator usage to prevent conflicting cache accesses for doubles sharing the 
		// same cache line (it's local to each thread)
		for(int k = CSR_matrix->indptr[i] ; k < CSR_matrix->indptr[(i+1)]; ++k){
			temp_acc+= ( vec->val[ CSR_matrix->col_index[k] ] ) * (CSR_matrix->val[k]); 
		} 		
		result_vec->val[i] = temp_acc;
	}
///////////////////////////////////////JOIN_THREADs////////////////////////////////////////////////

	#if CSV_MODE == 1
		double t1 = omp_get_wtime();
		if (t!=NULL) *t = t1 - t0;
	#endif
	
	#if LOGGING
		printf("\nMultiplying the CSR matrix with a vector and printing the resulting vector...\n");
		print_VEC(result_vec);
		printf("\n...Done\n");
	#endif
	return SUCCESS;
}


int cmp_coo_entries(const void *a, const void *b)
{
	const COO_ENTRY *A = a;
	const COO_ENTRY *B = b;

	//compare rows
	if (A->row < B->row) return -1;
	if (A->row > B->row) return  1;

	// same row, so compare columns
	if (A->col < B->col) return -1;
	if (A->col > B->col) return  1;

	printf("ERROR in SORTING read elements: duplicate element found for [%d][%d]\n", A->row, A->col);
	return 0;
}


int read_matrix_MTX(char* file_path, CSR_MATRIX* csr_ptr){

	int rows, cols, nnz;
	int *rows_array;
	int *cols_array;
	double *val_array;
	MM_typecode matcode;
	
	if ( mm_read_mtx_crd(file_path, &rows, &cols, &nnz, &rows_array, &cols_array, &val_array, &matcode) != 0 ){
		#if LOGGING
		fprintf(stderr, "\nError: Could not read the matrix file %s\n", file_path);
		#endif
		free(rows_array);
		free(cols_array);
		if(val_array!=NULL) free(val_array); // it can be null if matrix banner contains pattern descriptor
		return EXIT_FAILURE;
	}
	#if LOGGING
		printf("\n Read matrix with size:%dx%d  and  nnz:%d\n", rows, cols, nnz);

		printf("\nBANNER for %s\n[%s]\n", file_path, mm_typecode_to_str(matcode));
	#endif

	// CHECKS for complex elements (not supported)
	if ( (mm_is_complex(matcode) && mm_is_matrix(matcode) && 
			mm_is_sparse(matcode)) || mm_is_symmetric(matcode))
	{
		
		printf("\nERROR in read_matrix_MTX: this application does not support the following ");
		printf("Market Market type: [%s]\n", mm_typecode_to_str(matcode));
		
		free(rows_array);
		free(cols_array);
		if(val_array!=NULL) free(val_array); // it can be null if matrix banner contains pattern descriptor
		return EXIT_FAILURE;

	}
		
	COO_ENTRY *coo = (COO_ENTRY*) malloc(nnz * sizeof(COO_ENTRY));
	IsPointerNull(coo);
	if (mm_is_pattern(matcode)){
		for(int i=0; i < nnz; ++i){ //-1 because mtx file is 1 indexed
			coo[i].row = rows_array[i] -1;

			coo[i].col = cols_array[i] -1;

			coo[i].val = (double) 1;
		}
	}	
	for(int i=0; i < nnz; ++i){ //-1 because mtx file is 1 indexed
		coo[i].row = rows_array[i] -1;

		coo[i].col = cols_array[i] -1;

		coo[i].val = (double) val_array[i];

	}
	free(rows_array);
	free(cols_array);
	if(val_array!=NULL) free(val_array); // it can be null if matrix banner contains pattern descriptor 
	
	//order the coo entries using  qsort(*arr, n, size, *comp);
	qsort(coo, nnz, sizeof(COO_ENTRY), cmp_coo_entries);
	
	// Init a CSR matrix without indptr set
	if ( init_CSR_MATRIX( (rows + 1), nnz, csr_ptr) != SUCCESS)
	{
		return EXIT_FAILURE;
	}

	csr_ptr->banner = mm_typecode_to_str(matcode);

	for(int j=0; j < nnz; ++j){
		csr_ptr->col_index[j] = coo[j].col;
		csr_ptr->val[j] = coo[j].val;
		//add a 1 for each nnz value of the coo matrix (scrlling through rows) in the indptr[row index +1] array
		++csr_ptr->indptr[(coo[j].row + 1)]; 	
	}
	// clean coo
	free(coo);
	
	// make the cumulative sum of elements in indptr
	for(int p=1; p< (csr_ptr->indptr_length); ++p){
		csr_ptr->indptr[p] += csr_ptr->indptr[(p-1)];
	}
	
	#if LOGGING
	printf("\n Read CSR matrix:\n");
	print_CSR_matrix(CSR_matrix);
	#endif
	
	return SUCCESS;
}

// function for percentils qsort
int cmp_double(const void* a, const void* b) {

	double x = *(const double*)a;
	double y = *(const double*)b;
	
	if (x > y) return 1;
	if (x < y) return -1;
	return 0;
}


double percentile(const double* exec_time_array, int rounds, double percentile_val) {
	double sorted_array[rounds];
	for (int i = 0; i < rounds; i++){
		sorted_array[i] = exec_time_array[i];
	}
	qsort(sorted_array, rounds, sizeof(double), cmp_double);

	double k = percentile_val * (rounds - 1);
	int int_index = floor(k);
	double dec_index = k - int_index;

	if (int_index+1 < rounds){  //verify if the found percentile is the last element (as a precaution)
		// calculate the percentile as an interpolaion between the two elements in which the percentile has fallen
		return (sorted_array[int_index] + dec_index * (sorted_array[int_index + 1] - sorted_array[int_index]) );
		
	}
	return (sorted_array[int_index]);
}

