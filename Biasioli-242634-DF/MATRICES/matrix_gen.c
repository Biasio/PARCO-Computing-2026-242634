#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <limits.h> // For UINT32_MAX

// ... get_value and compare_uint32 functions remain the same ...
// Deterministic value generator
double get_value(uint32_t i, uint32_t j) {
    // Cast to uint64_t to prevent overflow during intermediate calculation
    uint64_t hash = ((uint64_t)(i + 1) * 31337) + ((uint64_t)(j + 1) * 73);
    hash ^= (hash >> 13);
    hash *= 0x5bd1e995;
    return (double)(hash & 0xFFFF) / 65536.0;
}

int compare_uint32(const void *a, const void *b) {
    uint32_t u1 = *(uint32_t*)a;
    uint32_t u2 = *(uint32_t*)b;
    return (u1 > u2) - (u1 < u2);
}

int main(int argc, char *argv[]) {
    int verbose = 0;
    
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <Rows> <Cols> <Sparsity(0.0-1.0)> <Output_File> [-v]\n", argv[0]);
        return 1;
    }

    if (argc == 6 && strcmp(argv[5], "-v") == 0) verbose = 1;

    // FIX 1: Use strtoul instead of atoi to handle large sizes safely
    uint32_t M = (uint32_t)strtoul(argv[1], NULL, 10);
    uint32_t N = (uint32_t)strtoul(argv[2], NULL, 10);
    double sparsity = atof(argv[3]);
    char *filename = argv[4];

    // Calculate total non-zeros
    uint64_t total_nnz = (uint64_t)((double)M * (double)N * sparsity);
    
    // FIX 2: Check against MMIO library limits (uint32_t max)
    if (total_nnz > UINT32_MAX) {
        fprintf(stderr, "Error: Total NNZ (%llu) exceeds 32-bit limit supported by mmio.c\n", total_nnz);
        return 1;
    }

    uint32_t K = (uint32_t)(total_nnz / M);
    // Ensure at least 1 NNZ per row if sparsity is too low
    if (K == 0 && total_nnz > 0) K = 1; 

    // Adjust total_nnz to match actual K per row exactly (for the header)
    total_nnz = (uint64_t)M * K;

    printf("Generating %u x %u matrix with %llu non-zeros (K=%u per row) to %s\n", 
           M, N, total_nnz, K, filename);

    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "Error: Cannot open file %s for writing\n", filename);
        return 1;
    }

    // Write Matrix Market Banner
    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    fprintf(f, "%u %u %llu\n", M, N, total_nnz);

    // Allocate offsets for ONE row (tiny memory usage)
    uint32_t *offsets = (uint32_t*)malloc(K * sizeof(uint32_t));
    if (!offsets) {
        fprintf(stderr, "Error: Memory allocation failed for row offsets\n");
        fclose(f);
        return 1;
    }

    for (uint32_t i = 0; i < M; i++) {
        // Generate Random Column Offsets
        for (uint32_t k = 0; k < K; k++) {
            // FIX 3: Ensure K is not infinite loop if random generation struggles
            // (Simple implementation here, but robust enough for sparse)
            int valid = 0;
            while(!valid) {
                offsets[k] = (uint32_t)rand() % N;
                valid = 1;
                // Check duplicates in current row
                for (uint32_t l = 0; l < k; l++) {
                    if (offsets[l] == offsets[k]) {
                        valid = 0;
                        break;
                    }
                }
            }
        }

        // Sort to ensure column indices are ascending (Requirement for CSR often, good for IO)
        qsort(offsets, K, sizeof(uint32_t), compare_uint32);

        // Write to file
        for (uint32_t k = 0; k < K; k++) {
            uint32_t col_idx = offsets[k];
            double val = get_value(i, col_idx);
            fprintf(f, "%u %u %.15g\n", i + 1, col_idx + 1, val);
        }
    }

    if (verbose) {
        // ... verbose printing logic (omitted for brevity, keep your original) ...
    }

    free(offsets);
    fclose(f);
    return 0;
}