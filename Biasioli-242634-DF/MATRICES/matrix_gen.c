#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

int main(int argc, char *argv[]) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <Rows> <Cols> <Sparsity> <Output_File>\n", argv[0]);
        return 1;
    }

    uint32_t M = (uint32_t)atoi(argv[1]);
    uint32_t N = (uint32_t)atoi(argv[2]);
    double sparsity = atof(argv[3]);
    char *filename = argv[4];

    // Calculate non-zeros per row
    uint32_t K = (uint32_t)(N * sparsity);
    if (K == 0) K = 1;
    if (K > N) K = N;
    
    uint64_t total_nnz = (uint64_t)M * K;
    
    printf("Generating %ux%u matrix with %u NNZ/row, total %llu NNZ\n", 
           M, N, K, total_nnz);

    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "Error in matrix_gen: cannot open file\n");
        return 1;
    }

    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    fprintf(f, "%u %u %llu\n", M, N, total_nnz);

    // Deterministic pattern: equally spaced columns
    uint32_t stride = N / K;
    if (stride == 0) stride = 1;
    
    for (uint32_t i = 0; i < M; i++) {
        // Each row starts at a different offset (deterministic based on row)
        uint32_t start = (i * 13) % stride;
        
        for (uint32_t k = 0; k < K; k++) {
            uint32_t col = (start + k * stride) % N;
            // Simple deterministic value
            double val = (double)((i * 1000 + col) % 1000) / 1000.0;
            fprintf(f, "%u %u %g\n", i + 1, col + 1, val);
        }
    }

    fclose(f);
    printf("Done.\n");
    return 0;
}