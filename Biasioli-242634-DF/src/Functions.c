#include "Functions.h"

extern int NWorkers = 0;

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



int Spmv_OPENMP(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int comm_size, double *t){

	COO_ENTRY* coo = *coo_ptr;
	double t0,t1;
	double temp_acc = 0.0;
	const int workers_count = comm_size-1;

	if ( IsPointerNull(mtx_info) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(coo) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(csr_indptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(result_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;


	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, 
			"LOGGING in Spmv_OPENMP: multiplying the CSR row "
			"with the vector.\n");

		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: csr_row %" PRIu32 ":\n", csr_ptr->global_row);
		print_CSR_ROW(csr_ptr);
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: vector:\n");
		print_VECTOR(vec_ptr);
	#endif

	#if !LOGGING
		t0 = omp_get_wtime();
	#endif
/////////////////////////////////////FORK_THREADs///////////////////////////////////////////////////
	#pragma omp parallel for

	for(int i=0; i <= mtx_info->row_dim; ++i)
	{
		double temp_acc = 0.0;
		uint32_t local_index = i / workers_count;

		for(uint32_t k = csr_indptr->val[i] ; k < csr_indptr->val[(i+1)]; ++k)
		{
			uint32_t col = coo[k].col;
			double val = coo[k].val;

			temp_acc += ( vec_ptr->val[col]) * val; 
		}
		result_ptr->val[local_index] = temp_acc;
	}
///////////////////////////////////////JOIN_THREADs////////////////////////////////////////////////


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




int Spmv_SERIAL(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, const int comm_size, double *t){

	COO_ENTRY* coo = *coo_ptr;
	double t0,t1;
	double temp_acc = 0.0;
	const int workers_count = comm_size-1;

	if ( IsPointerNull(mtx_info) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(coo) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(csr_indptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(result_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;


	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, 
			"LOGGING in Spmv_OPENMP: multiplying the CSR row "
			"with the vector.\n");

		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: csr_row %" PRIu32 ":\n", csr_ptr->global_row);
		print_CSR_ROW(csr_ptr);
		fprintf(log_ptr, "EXTENDED_LOGGING in Spmv_OPENMP: vector:\n");
		print_VECTOR(vec_ptr);
	#endif

	#if !LOGGING
		t0 = omp_get_wtime();
	#endif

	for(uint32_t i=0; i <= mtx_info->row_dim; ++i)
	{
		double temp_acc = 0.0;
		uint32_t local_index = i / workers_count;

		for(uint32_t k = csr_indptr->val[i] ; k < csr_indptr->val[(i+1)]; ++k)
		{
			uint32_t col = coo[k].col;
			double val = coo[k].val;

			temp_acc += ( vec_ptr->val[col]) * val; 
		}
		result_ptr->val[local_index] = temp_acc;
	}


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




int cmp_coo_by_rank(const void *a, const void *b){
	const COO_ENTRY *A = a;
	const COO_ENTRY *B = b;

	uint32_t rank_A = A->row % NWorkers;
    uint32_t rank_B = B->row % NWorkers;

	if (rank_A < rank_B) return -1;
    if (rank_A > rank_B) return  1;

	//same rank, so compare rows
	if (A->row < B->row) return -1;
	if (A->row > B->row) return  1;

	// same rank and row, so compare columns
	if (A->col < B->col) return -1;
	if (A->col > B->col) return  1;

	fprintf(log_ptr, "ERROR in cmp_coo_entries: duplicate element found for "
		"[%" PRIu32 "][%" PRIu32 "] and [%" PRIu32 "][%" PRIu32 "]\n", 
		A->row, A->col, B->row, B->col);
	return 0;
}



int read_matrix_MTX_COO(char* file_path, COO_ENTRY **coo, MATRIX_INFO* mtx_info){

	int ret_code = EXIT_SUCCESS;
	uint32_t *rows, *cols, *nnz;

	uint32_t *rows_array;
	uint32_t *cols_array;
	double *val_array;
	MM_typecode matcode;
	FILE* f=NULL;

	rows = &(mtx_info->row_dim);
	cols = &(mtx_info->col_dim);
	nnz = &(mtx_info->nnz);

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
		ret_code = EXIT_FAILURE;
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
		ret_code = EXIT_FAILURE;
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
		ret_code = EXIT_FAILURE;
		goto cleanup;
	} 
	
	if(N >= UINT32_MAX || M >= UINT32_MAX)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: matrix %s is too large.\n", 
				file_path);
		#endif
		ret_code = EXIT_FAILURE;
		goto cleanup;
	}

	if (f != NULL) fclose(f);
	
	#if LOGGING
			fprintf(log_ptr, 
				"LOGGING in read_matrix_MTX: found compatible sizes for the matrix\n");
	#endif

	if ( mm_read_mtx_crd(file_path, rows, cols, nnz, &rows_array, &cols_array, &val_array, &matcode) != 0 ){
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: could not parse the file %s\n", file_path);
		#endif
		ret_code = EXIT_FAILURE;
		goto cleanup;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: parsed the following matrix infos, "
			"size:%" PRIu32 "x%" PRIu32 " and  nnz:%" PRIu32 "\n", *rows, *cols, *nnz);

		fprintf(log_ptr, "BANNER for %s:\n[%s]\n", file_path, mm_typecode_to_str(matcode));
	#endif


	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: allocating COO matrix.\n");
	#endif
		
	*coo = (COO_ENTRY*) malloc(*nnz * sizeof(COO_ENTRY));
	if( IsPointerNull(coo) != EXIT_SUCCESS ) 
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in read_matrix_MTX: cannot allocate coo matrix entries\n");
		#endif
		ret_code = EXIT_FAILURE;
		goto cleanup;
	}

	if (mm_is_pattern(matcode)){
		for(uint32_t i=0; i < *nnz; ++i){ //-1 because mtx file is 1 indexed
			coo[i]->row = rows_array[i] -1;
			coo[i]->col = cols_array[i] -1;
			coo[i]->val = (double) 1;
		}
	}
	else
	{
		for(uint32_t i=0; i < *nnz; ++i){ //-1 because mtx file is 1 indexed
			coo[i]->row = rows_array[i] -1;
			coo[i]->col = cols_array[i] -1;
			coo[i]->val = (double) val_array[i];
		}
	}

	free(rows_array);
	free(cols_array);
	free(val_array);

	#if LOGGING
		fprintf(log_ptr, "LOGGING in read_matrix_MTX: ordering COO entries.\n");
	#endif

	MPI_Comm_size(MPI_COMM_WORLD, &NWorkers);
	--NWorkers; // MAster is not a worker, so -1

	//order the coo entries using  qsort(*arr, n, size, *comp);
	qsort(coo, *nnz, sizeof(COO_ENTRY), cmp_coo_by_rank);	
	
	cleanup:
	if (f != NULL) fclose(f);
	free(rows_array);
	free(cols_array);
	free(val_array);
	free(coo);
	if (ret_code == EXIT_FAILURE) return ret_code;

	return EXIT_SUCCESS;
}




int COO_to_CSR(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR* csr_indptr){
	const uint32_t rows = mtx_info->row_dim+1;
	COO_ENTRY *coo = *coo_ptr;

	// Init a CSR matrix without indptr set
	if ( init_rand_VEC(csr_indptr, rows, '2') != EXIT_SUCCESS)
	{
		#if LOGGING
			fprintf(log_ptr, "ERROR in COO_to_CSR: cannot allocate coo matrix entries\n");
		#endif
		goto cleanup;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in COO_to_CSR: converting COO into CSR.\n");
	#endif

	for(uint32_t j=0; j < mtx_info->nnz; ++j){
		//add a 1 for each nnz value of the coo matrix (scrolling through rows) in the indptr[row index +1] array
		int i = coo[j].row + 1;
		++(csr_indptr)->val[i];
	}
	
	// make the cumulative sum of elements in indptr
	for(uint32_t p=1; p < (csr_indptr)->length; ++p){
		csr_indptr->val[p] += (csr_indptr)->val[(p-1)];
	}
	
	#if LOGGING && EXTENDED_LOGGING
		fprintf(log_ptr, "EXTENDED_LOGGING in COO_to_CSR: parsed CSR matrix:\n");
		print_VECTOR(csr_indptr);
	#endif
	
	return EXIT_SUCCESS;

	cleanup:
	free((csr_indptr)->val);
	return EXIT_FAILURE;
}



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

