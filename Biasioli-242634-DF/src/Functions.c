#include "Functions.h"


int IsPointerNull (void* ptr) {
	if(ptr==NULL)		 
	{
		fprintf(log_ptr, "ERROR in IsPointerNull: pointer is NULL.\n");	
		return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}

int init_VEC (VECTOR* ptr, const uint32_t rows){

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_Vec: allocating VECTOR struct\n");
	#endif

	if(IsPointerNull(ptr) != EXIT_SUCCESS)
	{
		fprintf(log_ptr, "ERROR in Init_Vec: passed VECTOR struct is NULL\n");
		return EXIT_FAILURE;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_Vec: allocating val array\n");
	#endif

	ptr->length=rows;
	ptr->val=(double*)malloc(rows*(sizeof(double)));
	if( IsPointerNull(ptr->val) != EXIT_SUCCESS )
	{
		fprintf(log_ptr, "ERROR in Init_Vec: cannot allocate values array\n");
		return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}

int init_rand_VEC(VECTOR* ptr, const uint32_t rows, const char vec_pattern){
	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_rand_Vec: calling init_VEC\n");
	#endif

	if (init_VEC(ptr, rows) != EXIT_SUCCESS)
	{
		return EXIT_FAILURE;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_rand_Vec: Populating the random vector...\n");
	#endif

	for (uint32_t i=0; i<rows; ++i)
	{
		if(vec_pattern=='0')
		{
			ptr->val[i] = ( (double)rand() / (double) RAND_MAX ) * (RAND_max - RAND_min) + RAND_min;
		}
		else if(vec_pattern=='1')
		{
			ptr->val[i] = (double) 1;
		} 
		else if(vec_pattern=='2')
		{
			ptr->val[i] = (double) 0;
		} 
		else 
		{
			#if LOGGING
				fprintf(log_ptr, "ERROR in init_rand_VEC: unrecognized parameter for vec_pattern\n");	
			#endif
			free(ptr->val);
			return EXIT_FAILURE;
		}
		
		#if LOGGING && EXTENDED_LOGGING
			fprintf(log_ptr, "EXTENDED_LOGGING in init_rand_VEC: generated VECTOR:\n");
			print_VECTOR(ptr);
		#endif
	}
	#if LOGGING
		fprintf(log_ptr, "LOGGING in init_rand_VEC: Success\n");
	#endif
	return EXIT_SUCCESS;
}


void print_VECTOR(VECTOR* ptr){

	if( IsPointerNull(ptr) == EXIT_SUCCESS )
	{
		for (uint32_t i=0; i<ptr->length; ++i)
		{
			fprintf(log_ptr, SPACING_FLOAT, ptr->val[i]);
			fprintf(log_ptr, "\n");
		}
	}
	else
	{
		fprintf(log_ptr, "WARNING: print_VECTOR has received a NULL pointer\n");
	}
	
	return;
}

void clean_VECTOR (VECTOR* ptr){
	free(ptr->val);
	//free(ptr);
	return;
}



void clean_CSR_MTX(CSR_MATRIX* ptr){
	free(ptr->banner);
	free(ptr->indptr);
	free(ptr->col_index);
	free(ptr->val);
	//free(ptr);
	return;
}



int init_CSR_ROW(CSR_ROW* csr_ptr, const uint32_t length){

    if(length <= 0)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in Init_CSR_ROW: length parameter is <=0\n");
		#endif
		return EXIT_FAILURE;
	} 

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_CSR_ROW: allocating csr_row's arrays\n");
	#endif

    csr_ptr->col_index = (uint32_t*) malloc(length * sizeof(uint32_t));
    if( IsPointerNull(csr_ptr) != EXIT_SUCCESS) goto cleanup;

    csr_ptr->val = (double*) malloc(length *sizeof(double));
    if( IsPointerNull(csr_ptr) != EXIT_SUCCESS) goto cleanup;

    csr_ptr->nnz=length;
    csr_ptr->global_row=0;

    return EXIT_SUCCESS;

    cleanup:
	#if LOGGING
		fprintf(log_ptr, "ERROR in Init_CSR_ROW: allocation of arrays failed\n");
	#endif
    free(csr_ptr->col_index);
    free(csr_ptr->val);

    return EXIT_FAILURE;
}



void clean_CSR_ROW(CSR_ROW* csr_ptr){
    free(csr_ptr->col_index);
    free(csr_ptr->val);
    //free(csr_ptr);

    return;
}



void print_CSR_ROW(CSR_ROW* ptr){
	if(IsPointerNull(ptr) == EXIT_SUCCESS)
	{
		
		fprintf(log_ptr, "CSR Row: %" PRIu32 " NNZ: %" PRIu32 "\n", ptr->global_row, ptr->nnz);

		fprintf(log_ptr, SPACING_STRINGS SPACING_STRINGS "\n", "Col_ind", "Values");

		for (uint32_t i = 0; i < ptr->nnz; ++i) 
		{
			fprintf(log_ptr, SPACING_U, i);
			fprintf(log_ptr, SPACING_U, ptr->col_index[i]);
			fprintf(log_ptr, SPACING_FLOAT, ptr->val[i]);
			fprintf(log_ptr, "\n"); // Newline for the next row
		}
		fprintf(log_ptr, "\n");
	}
	else
	{
		fprintf(log_ptr, "WARNING: print_VECTOR has received a NULL pointer\n");
	}
	return;
}



void print_CSR_matrix(CSR_MATRIX* ptr){

	if(IsPointerNull(ptr) == EXIT_SUCCESS)
	{
		fprintf(log_ptr, "\nCSR Matrix: %s", ptr->banner);
		fprintf(log_ptr, "\nNNZ: %" PRIu32 "Rows: %" PRIu32 "\n", ptr->nnz, ptr->indptr_length - 1);

		fprintf(log_ptr, SPACING_STRINGS SPACING_STRINGS SPACING_STRINGS SPACING_STRINGS "\n",
			"Index", "IndPtr", "Col_ind", "Values");

		uint32_t limit = ptr->nnz;
		if (ptr->indptr_length > limit) limit = ptr->indptr_length;

		for (uint32_t i = 0; i < limit; ++i) 
		{
			fprintf(log_ptr, SPACING_U, i);

			if (i < ptr->indptr_length) {
				fprintf(log_ptr, SPACING_U, ptr->indptr[i]);
			} 
			else 
			{
				fprintf(log_ptr, SPACING_STRINGS, ""); // Empty space if array finished
			}

			if (i < ptr->nnz) 
			{
				fprintf(log_ptr, SPACING_U, ptr->col_index[i]);
				fprintf(log_ptr, SPACING_FLOAT, ptr->val[i]);
			}
			fprintf(log_ptr, "\n"); // Newline for the next row
		}
		fprintf(log_ptr, "\n");
	}
	else
	{
		fprintf(log_ptr, "WARNING: print_VECTOR has received a NULL pointer\n");
	}

	return;
}



int init_CSR_MATRIX (CSR_MATRIX* ptr, const uint32_t indptr_length, const uint32_t nnz, const uint32_t col_size){
	if(indptr_length <= 0 || nnz<=0 || col_size<=0)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in init_CSR_MATRIX: wrong parameters values"
				"indptr_length %" PRIu32 ", nnz = %" PRIu32 ", col_size=%" PRIu32 "\n",
				indptr_length, nnz, col_size);
		#endif
		return EXIT_FAILURE;
	}

	if(IsPointerNull(ptr) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in init_CSR_MATRIX: csr struct pointer is NULL");
		#endif
		return EXIT_FAILURE;
	}

	ptr->indptr = (uint32_t *)malloc(indptr_length*(sizeof(uint32_t))); 
	if(IsPointerNull(ptr->indptr) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in init_CSR_MATRIX: cannot allocate csr struct");
		#endif
		goto cleanup;
	}

	ptr->col_index = (uint32_t *)malloc(nnz*(sizeof(uint32_t))); 
	if(IsPointerNull(ptr->col_index) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in init_CSR_MATRIX: cannot allocate csr struct");
		#endif
		goto cleanup;
	}

	ptr->val = (double*)malloc(nnz*(sizeof(double))); 
	if(IsPointerNull(ptr->val) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in init_CSR_MATRIX: cannot allocate csr struct");
		#endif
		goto cleanup;
	}
	
	// assign other struct values
	ptr->indptr_length=indptr_length;
	ptr->col_dim=col_size;
	ptr->nnz=nnz;
	ptr->banner=NULL;
	
	//init the indptr array to 0
	for(uint32_t i=0; i<indptr_length; ++i)
	{
		ptr->indptr[i]=0;
	}
	return EXIT_SUCCESS;
	
	cleanup:
	free(ptr->banner);
	free(ptr->indptr);
	free(ptr->col_index);
	free(ptr->val);
	return EXIT_FAILURE;
}




int Spmv_OPENMP(CSR_ROW* csr_ptr, VECTOR* vec_ptr, double *t, VECTOR* result_ptr, const int comm_size){

	double t0,t1;
	double temp_acc = 0.0;

	uint32_t local_index = (csr_ptr->global_row) / (comm_size - 1);

	if ( IsPointerNull(csr_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(result_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;

	#if LOGGING
		fprintf(log_ptr, 
			"\nLOGGING in Spmv_OPENMP: multiplying the CSR row "
			"with the vector.\n");
	#endif

	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: csr_row %" PRIu32 ":\n", csr_ptr->global_row);
		print_CSR_ROW(csr_ptr);
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: vector:\n");
		print_VECTOR(vec_ptr);
	#endif

	#if !LOGGING
		t0 = omp_get_wtime();
	#endif
/////////////////////////////////////FORK_THREADs///////////////////////////////////////////////////
	#pragma omp parallel for reduction(+:temp_acc)
		for(uint32_t k = 0 ; k < csr_ptr->nnz; ++k){
			temp_acc+= ( vec_ptr->val[ csr_ptr->col_index[k] ] ) * (csr_ptr->val[k]); 
		}
///////////////////////////////////////JOIN_THREADs////////////////////////////////////////////////
	result_ptr->val[local_index] = temp_acc;
	
	#if !LOGGING
		t1 = omp_get_wtime();
		if (t!=NULL) *t = t1 - t0;
	#endif
	
	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: result VECTOR:\n");
		print_VECTOR(result_ptr);
	#endif

	return EXIT_SUCCESS;
}




int Spmv_SERIAL(CSR_ROW* csr_ptr, VECTOR* vec_ptr, double *t, VECTOR* result_ptr, const int comm_size){

	double t0,t1;
	double temp_acc = 0.0;

	uint32_t local_index = (csr_ptr->global_row) / (comm_size - 1);

	if ( IsPointerNull(csr_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(result_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;

	#if LOGGING
		fprintf(log_ptr, 
			"\nLOGGING in Spmv_SERIAL: multiplying the CSR row "
			"with the vector.\n");
	#endif

	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_SERIAL: csr_row %" PRIu32 ":\n", csr_ptr->global_row);
		print_CSR_ROW(csr_ptr);
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_SERIAL: vector:\n");
		print_VECTOR(vec_ptr);
	#endif
	

	#if !LOGGING
		t0 = omp_get_wtime();
	#endif

	for(uint32_t k = 0 ; k < csr_ptr->nnz; ++k){
		temp_acc+= ( vec_ptr->val[ csr_ptr->col_index[k] ] ) * (csr_ptr->val[k]); 
	}
	
	result_ptr->val[local_index] = temp_acc;
	
	#if !LOGGING
		t1 = omp_get_wtime();
		if (t!=NULL) *t = t1 - t0;
	#endif
	
	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_SERIAL: result VECTOR:\n");
		print_VECTOR(result_ptr);
	#endif

	return EXIT_SUCCESS;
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

	fprintf(log_ptr, "ERROR in cmp_coo_entries: duplicate element found for "
		"[%" PRIu32 "][%" PRIu32 "] and [%" PRIu32 "][%" PRIu32 "]\n", 
		A->row, A->col, B->row, B->col);
	return 0;
}



int read_matrix_MTX(char* file_path, CSR_MATRIX* csr_ptr){

	uint32_t rows, cols, nnz;
	uint32_t *rows_array;
	uint32_t *cols_array;
	double *val_array;
	MM_typecode matcode;
	FILE* f=NULL;

	#if LOGGING
		fprintf(log_ptr, 
			"LOGGING in read_matrix_MTX: parsing %s\n", file_path);
	#endif

	f = fopen(file_path, "r");

	if (f == NULL)
	{
		#if LOGGING
			fprintf(log_ptr, 
				"ERROR in read_matrix_MTX: could not open %s\n", file_path);
		#endif
		return EXIT_FAILURE;
	} 

	if( mm_read_banner(f, &matcode) != 0 )
	{
		#if LOGGING
			fprintf(log_ptr, 
				"ERROR in read_matrix_MTX: could not read the "
				"matrix banner\n");
		#endif
		goto cleanup;
	} 

	rewind(f);

	// CHECKS for complex elements (not supported)
	if ( (mm_is_complex(matcode) && mm_is_matrix(matcode) && 
			mm_is_sparse(matcode)) || mm_is_symmetric(matcode))
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: this application does not support the following "
				"Matrix Market type: [%s]\n", mm_typecode_to_str(matcode));
		#endif
		goto cleanup;
	}
	
	uint64_t N,M,v;
	// check for mtx size
	if( mm_read_mtx_crd_size_uint64(f, &N, &M, &v) != 0 )
	{
		#if LOGGING
			fprintf(log_ptr, 
				"ERROR in read_matrix_MTX: could not read the "
				"matrix file sizes %s\n", file_path);
		#endif
		goto cleanup;
	} 
	
	if(N >= UINT32_MAX || M >= UINT32_MAX)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: matrix %s is too large.\n", 
				file_path);
		#endif
		goto cleanup;
	}


	if (f != NULL) fclose(f);
	
	#if LOGGING
			fprintf(log_ptr, 
				"LOGGING in read_matrix_MTX: found compatible sizes for the matrix\n");
	#endif

	if ( mm_read_mtx_crd(file_path, &rows, &cols, &nnz, &rows_array, &cols_array, &val_array, &matcode) != 0 ){
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: could not parse the file %s\n", file_path);
		#endif
		goto cleanup;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: parsed the following matrix infos, "
			"size:%" PRIu32 "x%" PRIu32 " and  nnz:%" PRIu32 "\n", rows, cols, nnz);

		fprintf(log_ptr, "BANNER for %s:\n[%s]\n", file_path, mm_typecode_to_str(matcode));
	#endif


	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: allocating COO matrix.\n");
	#endif
		
	COO_ENTRY *coo = (COO_ENTRY*) malloc(nnz * sizeof(COO_ENTRY));
	if( IsPointerNull(coo) != EXIT_SUCCESS ) 
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: cannot allocate coo matrix entries\n");
		#endif
		goto cleanup;
	}

	if (mm_is_pattern(matcode)){
		for(uint32_t i=0; i < nnz; ++i){ //-1 because mtx file is 1 indexed
			coo[i].row = rows_array[i] -1;

			coo[i].col = cols_array[i] -1;

			coo[i].val = (double) 1;
		}
	}
	else
	{
		for(uint32_t i=0; i < nnz; ++i){ //-1 because mtx file is 1 indexed
			coo[i].row = rows_array[i] -1;

			coo[i].col = cols_array[i] -1;

			coo[i].val = (double) val_array[i];

		}
	}
	free(rows_array);
	free(cols_array);
	free(val_array);

	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: ordering COO entries.\n");
	#endif
	
	//order the coo entries using  qsort(*arr, n, size, *comp);
	qsort(coo, nnz, sizeof(COO_ENTRY), cmp_coo_entries);
	
	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: allocating the CSR matrix.\n");
	#endif
	// Init a CSR matrix without indptr set
	if ( init_CSR_MATRIX(csr_ptr, (rows + 1), nnz, cols) != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: cannot allocate coo matrix entries\n");
		#endif
		goto cleanup;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: converting COO into CSR.\n");
	#endif

	csr_ptr->banner = mm_typecode_to_str(matcode);
	
	for(uint32_t j=0; j < nnz; ++j){
		csr_ptr->col_index[j] = coo[j].col;
		csr_ptr->val[j] = coo[j].val;
		//add a 1 for each nnz value of the coo matrix (scrolling through rows) in the indptr[row index +1] array
		++csr_ptr->indptr[(coo[j].row + 1)]; 	
	}
	// clean coo
	free(coo);
	
	// make the cumulative sum of elements in indptr
	for(uint32_t p=1; p< (csr_ptr->indptr_length); ++p){
		csr_ptr->indptr[p] += csr_ptr->indptr[(p-1)];
	}
	
	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, "EXTENDED_LOGGING in read_matrix_MTX: parsed CSR matrix:\n");
		print_CSR_matrix(csr_ptr);
	#endif
	
	return EXIT_SUCCESS;

	cleanup:
	if (f != NULL) fclose(f);
	free(rows_array);
	free(cols_array);
	free(val_array);
	free(coo);
	free(csr_ptr->banner);
	free(csr_ptr->indptr);
	free(csr_ptr->col_index);
	free(csr_ptr->val);
	return EXIT_FAILURE;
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

	double k = percentile_val * ((double) (rounds - 1));
	int int_index = floor(k);
	double dec_index = k - int_index;

	if (int_index+1 < rounds){  //verify if the found percentile is the last element (as a precaution)
		// calculate the percentile as an interpolaion between the two elements in which the percentile has fallen
		return (sorted_array[int_index] + dec_index * (sorted_array[int_index + 1] - sorted_array[int_index]) );
		
	}
	return (sorted_array[int_index]);
}

