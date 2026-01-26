
#include "MPI_functions.h"


void Init_checks(int* arg_num, int* comm_count, int* rank){
		// check for comm size
	if(*comm_count<2)
	{
		if(*rank == 0)
		{
			fprintf(stderr,
				"ERROR: launch mpiexec with at least 2 processes!\n");
		}
		MPI_Abort(MPI_COMM_WORLD,EXIT_FAILURE);
	}

	//check for program arguments
	if (*arg_num != 2)
	{
		if(*rank == 0)
		{
			fprintf(stderr,
				"\nUsage: Program <path-to-mtx-file> <max-num-of-threads>\n>");
			fprintf(stderr,
				"\nrand-vec-pattern is one of:\n0=random for the full range of RAND_MIN and RAND_MAX.\n1=All ones.\n2=All zeroes\n");
		}
		MPI_Abort(MPI_COMM_WORLD,EXIT_FAILURE);
	}
	return;
}

void root_distribute(CSR_MATRIX *csr_matrix_a, VECTOR* vec_b, int *comm_size, int *rank, MPI_Request request){
    // Send matrix entries in a 1D distribution by rows.
    // Cycle through row index (=i)

if(rank == 0)
{
    // send VEC_B as a broadcast 
    int MPI_Bcast(vec_b->length,
              1,
              MPI_INT,
              0,
              MPI_COMM_WORLD);
    int MPI_Bcast(vec_b->double,
              vec_b->length,
              MPI_DOUBLE,
              0,
              MPI_COMM_WORLD);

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
            bool valid=false;
            for(int k=0; k < nz_row; ++k){
               if ( vec_b->val[ csr_matrix_a->col_index[nz_offset + k] ] != (double) 0 )
               {
                    valid=true;
                    break;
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
return;
}


void root_gather_results(){

}