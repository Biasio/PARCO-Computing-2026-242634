
#include "MPI_functions.h"


int Init_checks(int* arg_num, int* comm_count, int* rank){
		// check for comm size
	if(*comm_count<2)
	{
		if(*rank == 0)
		{
			fprintf(stderr,
				"ERROR: launch mpiexec with at least 2 processes!\n");
		}
        return EXIT_FAILURE;
	}

	//check for program arguments
	if (*arg_num != 2)
	{
		if(*rank == 0)
		{
			fprintf(stderr,
				"\nUsage: Program <path-to-mtx-file> <max-num-of-threads>\n>");
		}
        return EXIT_FAILURE;
	}
	return SUCCESS;
}

int data_distribute(CSR_MATRIX *csr_matrix_a, VECTOR* vec_b, int *comm_size, int *rank, MPI_Request request){
    
//////////////////// VECTOR COMMUNICATION /////////////////////////////////
    // send vec length this allows to allocate necessary space for 
    // further communications
    // NOTE: only rank 0 sends other receives in a same named buffer variable (local to the ranks).
    MPI_Bcast( &(vec_b->length),
        1,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    if(rank != 0)    
    {
        // ranks different from 0 
        // have to allocate the space necessary for receiving vector data
        vec_b->val=(double*) malloc(vec_b->length * sizeof(double));
    }

    // send vec values
    // NOTE: only rank 0 sends other receives in a same named buffer variable (local to the ranks).
    MPI_Bcast( (vec_b->val),
                (vec_b->length),
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD);
    
    // Rank 0 sends matrix entries in a 1D partioning cyclic manner by rows.
    if(rank == 0)
    {
        //cycle through rows (indptr_length-1)
        for(int i=0; i < (csr_matrix_a->indptr_length -1); ++i)
        {
            // cycle through ranks in comm_size -1 (rank 0 is the master not a worker) and 
            // add 1 to avoid dest_rank = 0.
            int dest_rank = i % (*comm_size - 1) + 1;
            
            // calculate nnz for the i-indexed row
            int nz_row = csr_matrix_a->indptr[(i+1)] - csr_matrix_a->indptr[i];
            int nz_offset = csr_matrix_a->indptr[i];

            //If there's at least a non zero element in this row
            if( nz_row > 0 )
            {
                // cycles through nz objects of the vector
                bool valid = false;

            //PARALLELIZE THIS LOOP AND make valid variable ORed across threads
            #pragma omp parallel for reduction(||:valid)
                for(int k=0; k < nz_row; ++k){
                    // this next if skips remaining checks work if valid is already true.
                    // Cannot break because in an omp for, and iterations number must 
                    // be deterministic.
                    if (valid) continue; 
                    if ( vec_b->val[ csr_matrix_a->col_index[nz_offset + k] ] != (double) 0 )
                {
                        valid=true;
                }
                }
                // if there is at least a nz value matching the row of the matrix in the vector, 
                // start transmittinng the rows or otherwise skip the transmission.
                if(valid)
                {
                    // send global row index
                    MPI_Isend(&i,
                        1,
                        MPI_INT,
                        dest_rank,
                        1,
                        MPI_COMM_WORLD,
                        &request);

                    // send col index for the current row
                    MPI_Isend(&(csr_matrix_a->col_index[nz_offset]),
                        nz_row,
                        MPI_INT,
                        dest_rank,
                        2,
                        MPI_COMM_WORLD,
                        &request);
                    
                    MPI_Isend(&(csr_matrix_a->val[nz_offset]),
                        nz_row,
                        MPI_DOUBLE,
                        dest_rank,
                        3,
                        MPI_COMM_WORLD,
                        &request);
                }
            }
        }
    } 
    else

    return SUCCESS;
}


int root_gather_results(){
    return EXIT_FAILURE;

}