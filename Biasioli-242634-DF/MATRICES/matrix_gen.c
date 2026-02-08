#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>
#include <time.h>


#define VAL_MIN -1000.0
#define VAL_MAX 1000.0


int main(int argc, char *argv[]) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <Rows> <Cols> <row_nnz> <Output_File>\n", argv[0]);
        fprintf(stderr, "  row_nnz: Number of non-zeros per row (1 to Cols)\n");
        fprintf(stderr, "  Value range: [%.2f, %.2f]\n", VAL_MIN, VAL_MAX);
        return 1;
    }

    uint32_t M = (uint32_t)atoi(argv[1]);
    uint32_t N = (uint32_t)atoi(argv[2]);
    uint32_t K = (uint32_t)atoi(argv[3]);  // Non-zeros per row
    char *filename = argv[4];

    if (K == 0) {
        fprintf(stderr, "Error: row_nnz must be at least 1\n");
        return 1;
    }
    
    if (K > N) {
        fprintf(stderr, "Error: row_nnz (%" PRIu32 ") cannot exceed number of columns (%" PRIu32 ")\n", K, N);
        return 1;
    }
 
    srand((unsigned int)time(NULL));
    
    uint64_t total_nnz = (uint64_t)M * K;

    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "Error in matrix_gen: cannot open file\n");
        return 1;
    }

    // Write Matrix Market header
    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    fprintf(f, "%" PRIu32 " %" PRIu32 " %" PRIu64 "\n", M, N, total_nnz);

    uint32_t stride = N / K;
    if (stride == 0) stride = 1;
    
    for (uint32_t i = 0; i < M; i++) {
        // Each row starts at a different offset
        uint32_t start = (i * 13) % stride;
        
        for (uint32_t k = 0; k < K; k++) {
            uint32_t col = (start + k * stride) % N;
            
            // Random double in [VAL_MIN, VAL_MAX]
            double val = VAL_MIN + ((double)rand() / RAND_MAX) * (VAL_MAX - VAL_MIN);
            
            fprintf(f, "%" PRIu32 " %" PRIu32 " %.15g\n", i + 1, col + 1, val);
        }
    }

    fclose(f);

    double density = (double)total_nnz / (M * N);
    double sparsity = 1.0 - density;

    printf("Matrix generation complete: Size %" PRIu32 "x%" PRIu32  ", Sparsity: %.2f%%\n", M, N, sparsity);
    return 0;
}