#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>

int main(int argc, char *argv[]) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <Rows> <Cols> <row_nnz> <Output_File>\n", argv[0]);
        fprintf(stderr, "  row_nnz: Number of non-zeros per row (1 to Cols)\n");
        return 1;
    }

    uint32_t M = (uint32_t)atoi(argv[1]);
    uint32_t N = (uint32_t)atoi(argv[2]);
    uint32_t K = (uint32_t)atoi(argv[3]);  // Non-zeros per row
    char *filename = argv[4];

    // Validate K
    if (K == 0) {
        fprintf(stderr, "Error: row_nnz must be at least 1\n");
        return 1;
    }
    
    if (K > N) {
        fprintf(stderr, "Error: row_nnz (%u) cannot exceed number of columns (%u)\n", K, N);
        return 1;
    }
    
    // Calculate statistics
    uint64_t total_nnz = (uint64_t)M * K;
    double density = (double)K / N;  // Actual density (0.0 to 1.0)
    
    printf("Generating %ux%u matrix:\n", M, N);
    printf("  - Non-zeros per row: %u\n", K);
    printf("  - Total non-zeros: %llu\n", total_nnz);
    printf("  - Density: %.6f%%\n", 100.0 * density);
    printf("  - Output file: %s\n", filename);

    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "Error in matrix_gen: cannot open file\n");
        return 1;
    }

    // Write Matrix Market header
    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    fprintf(f, "%u %u %llu\n", M, N, total_nnz);

    // Deterministic pattern: equally spaced columns
    uint32_t stride = N / K;
    if (stride == 0) stride = 1;
    
    for (uint32_t i = 0; i < M; i++) {
        // Each row starts at a different offset
        uint32_t start = (i * 13) % stride;
        
        for (uint32_t k = 0; k < K; k++) {
            uint32_t col = (start + k * stride) % N;
            
            // Simple deterministic value (range: 0.0 to 1.0)
            // This ensures reproducibility
            double val = (double)((i * 1000 + col) % 1000) / 1000.0;
            
            // Convert to -1.0 to 1.0 range for better numerical properties
            val = 2.0 * val - 1.0;
            
            fprintf(f, "%u %u %.15g\n", i + 1, col + 1, val);
        }
    }

    fclose(f);

    double sparsity = (double) (1.0 - ( (long double) total_nnz / (( long double) M*N)));

    printf("Matrix generation complete: Size %" PRIu32 "x%" PRIu32  ", Sparsity: %.2f\n", M,N,sparsity);
    return 0;
}