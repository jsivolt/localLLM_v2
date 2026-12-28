// Minimal STREAM-like memory bandwidth test. Usage: membw <threads> [MiB per array]
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char **argv) {
    int th = argc > 1 ? atoi(argv[1]) : 10;
    size_t mib = argc > 2 ? atol(argv[2]) : 1024;
    size_t n = mib * 1048576 / 8;
    omp_set_num_threads(th);
    double *a = aligned_alloc(64, n * 8), *b = aligned_alloc(64, n * 8), *c = aligned_alloc(64, n * 8);
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
    double best[4] = {0, 0, 0, 0};
    const char *nm[4] = {"copy", "scale", "add", "triad"};
    double bytes[4] = {16.0 * n, 16.0 * n, 24.0 * n, 24.0 * n};
    for (int it = 0; it < 8; it++) {
        double t[4];
        t[0] = omp_get_wtime();
#pragma omp parallel for
        for (size_t i = 0; i < n; i++) c[i] = a[i];
        t[0] = omp_get_wtime() - t[0];
        t[1] = omp_get_wtime();
#pragma omp parallel for
        for (size_t i = 0; i < n; i++) b[i] = 3.0 * c[i];
        t[1] = omp_get_wtime() - t[1];
        t[2] = omp_get_wtime();
#pragma omp parallel for
        for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
        t[2] = omp_get_wtime() - t[2];
        t[3] = omp_get_wtime();
#pragma omp parallel for
        for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
        t[3] = omp_get_wtime() - t[3];
        for (int k = 0; k < 4; k++) { double bw = bytes[k] / t[k] / 1e9; if (bw > best[k]) best[k] = bw; }
    }
    printf("threads=%d array=%zu MiB:", th, mib);
    for (int k = 0; k < 4; k++) printf(" %s=%.1f GB/s", nm[k], best[k]);
    printf("\n");
    return 0;
}
