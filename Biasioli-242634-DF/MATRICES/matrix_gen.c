#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/* * Minimalist Weak-Scaling Matrix Generator
 * - Generates Matrix Market (.mtx) format.
 * - Handles non-square (rectangular) matrices.
 * - Guarantees Symmetry of Structure where indices allow (truncated symmetry).
 * - Guarantees Perfect Load Balance: Exactly the same NNZ per row.
 * - Memory Usage: O(N) (Streams to file, row-buffer for printing).
 */

// Deterministic value generator
double get_value(uint32_t i, uint32_t j) {
    uint32_t hash = (i + 1) * 31337 + (j + 1) * 73;
    hash ^= (hash >> 13);
    hash *= 0x5bd1e995;
    return (double)(hash & 0xFFFF) / 65536.0;
}

// Comparison for qsort
int compare_uint32(const void *a, const void *b) {
    uint32_t u1 = *(uint32_t*)a;
    uint32_t u2 = *(uint32_t*)b;
    return (u1 > u2) - (u1 < u2);
}

int main(int argc, char *argv[]) {
    // 1. Argument Parsing
    int verbose = 0;
    
    // Check for optional -v flag
    if (argc == 6 && strcmp(argv[5], "-v") == 0) {
        verbose = 1;
    } else if (argc != 5) {
        fprintf(stderr, "Usage: %s <rows> <cols> <sparsity> <output_file> [-v]\n", argv[0]);
        fprintf(stderr, "Example: %s 10 10 0.5 matrix.mtx -v\n", argv[0]);
        return 1;
    }

    long long rows_in = atoll(argv[1]);
    long long cols_in = atoll(argv[2]);
    double sparsity = atof(argv[3]);
    const char *filename = argv[4];

    // 2. Validation
    if (rows_in <= 0 || cols_in <= 0) {
        fprintf(stderr, "Error: Dimensions must be positive integers.\n");
        return 1;
    }
    if (sparsity <= 0.0 || sparsity > 1.0) {
        fprintf(stderr, "Error: Sparsity must be between 0.0 and 1.0.\n");
        return 1;
    }

    uint32_t M = (uint32_t)rows_in;
    uint32_t N = (uint32_t)cols_in;

    // 3. Calculate Non-Zeros per Row (K)
    uint32_t K = (uint32_t)(sparsity * N);
    if (K == 0) K = 1;
    if (K > N) K = N;

    // 4. Generate Deterministic Pattern Offsets (Circulant/Stencil)
    uint32_t *offsets = (uint32_t*)malloc(K * sizeof(uint32_t));
    if (!offsets) {
        fprintf(stderr, "Error: Memory allocation failed.\n");
        return 1;
    }

    uint32_t count = 0;
    
    // Diagonal/Center element
    if (K % 2 != 0) {
        offsets[count++] = 0;
    }

    // Symmetric Pairs {+d, -d}
    uint32_t dist = 1;
    while (count < K) {
        if (dist > N / 2) break; 
        offsets[count++] = dist;
        if (count < K && (N - dist) != dist) {
            offsets[count++] = N - dist;
        }
        dist++;
    }

    qsort(offsets, count, sizeof(uint32_t), compare_uint32);
    K = count; 

    // 5. Stream Output to File
    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "Error: Could not open output file %s\n", filename);
        free(offsets);
        return 1;
    }

    unsigned long long total_nnz = (unsigned long long)M * K;

    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    fprintf(f, "%u %u %llu\n", M, N, total_nnz);

    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t k = 0; k < K; k++) {
            uint32_t j = (i + offsets[k]) % N;
            double val = get_value(i, j);
            fprintf(f, "%u %u %.6g\n", i + 1, j + 1, val);
        }
    }

    fclose(f);

    printf("Generated %ux%u matrix with %llu non-zeros (K=%u per row) to %s\n", 
           M, N, total_nnz, K, filename);

    // 6. Optional Verbose Print (Dense Grid)
    if (verbose) {
        printf("\nFull Matrix Structure (Values rounded for display):\n");
        
        // Allocate a single row buffer to reconstruct dense rows on the fly.
        // This keeps memory O(N) instead of O(M*N).
        double *row_buf = (double*)calloc(N, sizeof(double));
        if (!row_buf) {
            fprintf(stderr, "Error: Memory allocation for verbose print failed.\n");
            free(offsets);
            return 1;
        }

        for (uint32_t i = 0; i < M; i++) {
            // Fill the buffer with non-zeros for the current row
            for (uint32_t k = 0; k < K; k++) {
                uint32_t j = (i + offsets[k]) % N;
                row_buf[j] = get_value(i, j);
            }

            // Print the full dense row
            for (uint32_t j = 0; j < N; j++) {
                if (row_buf[j] == 0.0) {
                    printf("  0.00 ");
                } else {
                    printf("%6.2f ", row_buf[j]);
                }
            }
            printf("\n");

            // Reset buffer for next iteration
            // We only need to clear the non-zero spots to be efficient, 
            // but memset is safer and fast enough for debug printing.
            memset(row_buf, 0, N * sizeof(double));
        }
        
        free(row_buf);
    }

    free(offsets);
    return 0;
}
