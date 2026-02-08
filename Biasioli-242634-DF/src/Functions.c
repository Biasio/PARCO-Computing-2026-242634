#include "Functions.h"

int NWorkers = 0;

#if LOGGING
    FILE* log_ptr;
#endif


int IsPointerNull (void* ptr) {
	if(ptr==NULL)		
	{
		#if LOGGING
		fprintf(log_ptr, "ERROR in IsPointerNull: pointer is NULL.\n");	
		#endif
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
		#if LOGGING
		fprintf(log_ptr, "ERROR in Init_Vec: passed VECTOR struct is NULL\n");
		#endif
		return EXIT_FAILURE;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_Vec: allocating val array\n");
	#endif

	ptr->length=rows;
	ptr->val=(double*)malloc(rows*(sizeof(double)));
	if( IsPointerNull(ptr->val) != EXIT_SUCCESS )
	{
		#if LOGGING
		fprintf(log_ptr, "ERROR in Init_Vec: cannot allocate values array\n");
		#endif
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
	}
	#if LOGGING
		fprintf(log_ptr, "LOGGING in init_rand_VEC: Success\n");
	#endif
	return EXIT_SUCCESS;
}

#if LOGGING
void print_VECTOR(VECTOR* ptr){

	if( IsPointerNull(ptr) == EXIT_SUCCESS )
	{
		fprintf(log_ptr, SPACING_STRINGS SPACING_STRINGS "\n",
			"Index", "Value");

		for (uint32_t i=0; i<ptr->length; ++i)
		{
			fprintf(log_ptr, SPACING_U, i);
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


void print_VECTOR_UINT(VECTOR_UINT* ptr){

	if( IsPointerNull(ptr) == EXIT_SUCCESS )
	{
		fprintf(log_ptr, SPACING_STRINGS SPACING_STRINGS "\n",
			"Index", "Value");
		for (uint32_t i=0; i<ptr->length; ++i)
		{
			fprintf(log_ptr, SPACING_U, i);
			fprintf(log_ptr, SPACING_U, ptr->val[i]);
			fprintf(log_ptr, "\n");
		}
	}
	else
	{
		fprintf(log_ptr, "WARNING: print_VECTOR has received a NULL pointer\n");
	}
	
	return;
}



void print_COO_array(COO_ENTRY** coo_ptr, const uint32_t length){
	if( IsPointerNull(*coo_ptr) == EXIT_SUCCESS )
	{
		fprintf(log_ptr,
			SPACING_STRINGS SPACING_STRINGS SPACING_STRINGS,
			"row index", "column index", "value\n" );

		for (uint32_t i=0; i< length; ++i)
		{
			fprintf(log_ptr,
				SPACING_U SPACING_U SPACING_FLOAT "\n",
				(*coo_ptr)[i].row, (*coo_ptr)[i].col, (*coo_ptr)[i].val);
		}
	}
	else
	{
		fprintf(log_ptr, "WARNING: print_COO_array has received a NULL pointer\n");
	}
	return;
}
#endif




int init_VEC_UINT (VECTOR_UINT* ptr, const uint32_t rows){

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_Vec_UINT: allocating VECTOR struct\n");
	#endif

	if(IsPointerNull(ptr) != EXIT_SUCCESS)
	{
		#if LOGGING
		fprintf(log_ptr, "ERROR in Init_Vec: passed VECTOR struct is NULL\n");
		#endif
		return EXIT_FAILURE;
	}

	#if LOGGING
		fprintf(log_ptr, "LOGGING in Init_Vec: allocating val array\n");
	#endif

	ptr->length=rows;
	ptr->val=(uint32_t*) calloc(rows, sizeof(uint32_t));
	if( IsPointerNull(ptr->val) != EXIT_SUCCESS )
	{
		#if LOGGING
		fprintf(log_ptr, "ERROR in Init_Vec: cannot allocate values array\n");
		#endif
		return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}




int Spmv_OPENMP(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR_UINT* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, double *t){

	if ( IsPointerNull(mtx_info) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(*coo_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(csr_indptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(result_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;


	#if LOGGING
		fprintf(log_ptr,
			"LOGGING in Spmv_OPENMP: multiplying the CSR row "
			"with the vector.\n");
	#endif

	if (t!=NULL) *t = omp_get_wtime();

	#pragma omp parallel for
/////////////////////////////////////FORK_THREADs///////////////////////////////////////////////////
	// i is the local index
    for (uint32_t i = 0; i < (csr_indptr->length - 1); ++i) {
        double temp_acc = 0.0;
   
		//k is the global index for nnz entries
        for (uint32_t k = csr_indptr->val[i]; k < csr_indptr->val[i+1]; ++k) {	
            uint32_t global_col = (*coo_ptr)[k].col;
           
            temp_acc += (*coo_ptr)[k].val * vec_ptr->val[global_col];
        }
       
        result_ptr->val[i] = temp_acc;
    }

///////////////////////////////////////JOIN_THREADs////////////////////////////////////////////////

	if (t!=NULL) *t = omp_get_wtime() - *t;
	
	return EXIT_SUCCESS;
}




int Spmv_SERIAL(MATRIX_INFO* mtx_info, COO_ENTRY** coo_ptr, VECTOR_UINT* csr_indptr, VECTOR* vec_ptr, VECTOR* result_ptr, double *t){

	if ( IsPointerNull(mtx_info) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(*coo_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(csr_indptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(vec_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;
	if ( IsPointerNull(result_ptr) != EXIT_SUCCESS) return EXIT_FAILURE;

	#if LOGGING
		fprintf(log_ptr,
			"LOGGING in Spmv_SERIAL: multiplying the CSR row "
			"with the vector.\n");
	#endif

	if (t!=NULL) *t = omp_get_wtime();

	// i is the local index
    for (uint32_t i = 0; i < (csr_indptr->length - 1); ++i) {
        double temp_acc = 0.0;
   
		//k is the global index for nnz entries
        for (uint32_t k = csr_indptr->val[i]; k < csr_indptr->val[i+1]; ++k) {	
            uint32_t global_col = (*coo_ptr)[k].col;
           
            temp_acc += (*coo_ptr)[k].val * vec_ptr->val[global_col];
        }
       
        result_ptr->val[i] = temp_acc;
    }

	if (t!=NULL) *t = omp_get_wtime() - *t;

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
	
	#if LOGGING
	fprintf(log_ptr, "ERROR in cmp_coo_entries: duplicate element found for "
		"[%" PRIu32 "][%" PRIu32 "] and [%" PRIu32 "][%" PRIu32 "]\n",
		A->row, A->col, B->row, B->col);
	#endif

	return 0;
}

int custom_mm_read_mtx_COO(char *fname, uint32_t *M, uint32_t *N, uint32_t *nz, COO_ENTRY **coo, MM_typecode *matcode){
    int ret_code;
    FILE *f;

    if (strcmp(fname, "stdin") == 0) f=stdin;
    else
    if ((f = fopen(fname, "r")) == NULL)
        return MM_COULD_NOT_READ_FILE;

    if ((ret_code = mm_read_banner(f, matcode)) != 0)
    {
        if (f != stdin) fclose(f);
        return ret_code;
    }

    if (!(mm_is_valid(*matcode) && mm_is_sparse(*matcode) && 
            mm_is_matrix(*matcode)))
    {
        if (f != stdin) fclose(f);
        return MM_UNSUPPORTED_TYPE;
    }

    if ((ret_code = mm_read_mtx_crd_size(f, M, N, nz)) != 0)
    {
        if (f != stdin) fclose(f);
        return ret_code;
    }

    if (mm_is_real(*matcode) || mm_is_pattern(*matcode))
    {
        ret_code = custom_mm_read_mtx_COO_data(f, *nz, coo, *matcode);
        if (ret_code != 0) 
        {
            if (f != stdin) fclose(f);
            return ret_code;
        }
    }
    else
    {
        if (f != stdin) fclose(f);
        return MM_UNSUPPORTED_TYPE;
    }

    if (f != stdin) fclose(f);
    return 0;
}

int custom_mm_read_mtx_COO_data(FILE *f, uint32_t nz, COO_ENTRY** coo, MM_typecode matcode){
    uint32_t i;
    uint32_t r_temp, c_temp;
    double v_temp;
    
    if (mm_is_real(matcode))
    {
        for (i=0; i<nz; i++)
        {
            if (fscanf(f, "%" SCNu32 " %" SCNu32 " %lg\n", 
                &r_temp, &c_temp, &v_temp) != 3) return MM_PREMATURE_EOF;
            
            
            (*coo)[i].row = r_temp - 1;
            (*coo)[i].col = c_temp - 1;
            (*coo)[i].val = v_temp;
        }
    }
    else if (mm_is_pattern(matcode))
    {
        for (i=0; i<nz; i++)
        {
            if (fscanf(f, "%" SCNu32 " %" SCNu32,
                 &r_temp, &c_temp) != 2) return MM_PREMATURE_EOF;

            
            (*coo)[i].row = r_temp - 1;
            (*coo)[i].col = c_temp - 1;
            (*coo)[i].val = 1.0; 
        }
    }
    else
        return MM_UNSUPPORTED_TYPE;

    return 0;
}

int read_matrix_MTX_COO(char* file_path, COO_ENTRY **coo, MATRIX_INFO* mtx_info){

    int ret_code = EXIT_SUCCESS;
    uint32_t *rows = &(mtx_info->row_dim);
    uint32_t *cols = &(mtx_info->col_dim);
    uint32_t *nnz = &(mtx_info->nnz);

    // Removed: uint32_t *rows_array, *cols_array; double *val_array;
    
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
    f = NULL;
    
    #if LOGGING
            fprintf(log_ptr,
                "LOGGING in read_matrix_MTX: found compatible sizes for the matrix\n");
            fprintf(log_ptr, "LOGGING in read_matrix_MTX: allocating COO matrix.\n");
    #endif

    // ALLOCATE COO based on the size we just read
    *coo = (COO_ENTRY*) malloc(v * sizeof(COO_ENTRY));
    if( IsPointerNull(*coo) != EXIT_SUCCESS )
    {
        #if LOGGING
            fprintf(log_ptr, "ERROR in read_matrix_MTX: cannot allocate coo matrix entries\n");
        #endif
        ret_code = EXIT_FAILURE;
        goto cleanup;
    }

    // Call reader passing the allocated buffer
    if ( custom_mm_read_mtx_COO(file_path, rows, cols, nnz, coo, &matcode) != 0 ){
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
        fprintf(log_ptr, "LOGGING in read_matrix_MTX: ordering COO entries.\n");
    #endif

    // Loops for filling COO removed here, as it is now done inside mm_read_mtx_crd_data

    MPI_Comm_size(MPI_COMM_WORLD, &NWorkers);
    --NWorkers; // Master is not a worker, so -1
    if (NWorkers <= 0)
    {
        #if LOGGING
            fprintf(log_ptr, "ERROR in read_matrix_MTX: Nworkers variable is <=0.\n");
        #endif
        ret_code = EXIT_FAILURE;
        goto cleanup;
    }
    //order the coo entries using  qsort(*arr, n, size, *comp);
    qsort(*coo, *nnz, sizeof(COO_ENTRY), cmp_coo_by_rank);  

    cleanup:
    if (f != NULL) fclose(f);
    // Removed free calls for intermediate arrays
    
    if (ret_code != EXIT_FAILURE) return EXIT_SUCCESS;

    free(*coo);
    *coo = NULL;
    return EXIT_FAILURE;
}



int cmp_double(const void* a, const void* b) {

	double x = *(const double*)a;
	double y = *(const double*)b;
	
	if (x > y) return 1;
	if (x < y) return -1;
	return 0;
}


double percentile(const double* exec_time_array, int count, double percentile_val) {
	double sorted_array[count];
	for (int i = 0; i < count; i++){
		sorted_array[i] = exec_time_array[i];
	}
	qsort(sorted_array, count, sizeof(double), cmp_double);

	double k = percentile_val * ((double) (count - 1));
	int int_index = floor(k);
	double dec_index = k - int_index;

	if (int_index+1 < count){  //verify if the found percentile is the last element (as a precaution)
		// calculate the percentile as an interpolaion between the two elements in which the percentile has fallen
		return (sorted_array[int_index] + dec_index * (sorted_array[int_index + 1] - sorted_array[int_index]) );
		
	}
	return (sorted_array[int_index]);
}

