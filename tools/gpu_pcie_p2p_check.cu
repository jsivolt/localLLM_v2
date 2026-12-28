// Phase J1: PCIe transfer (H2D/D2H with verification), compute (verified vs CPU), and peer-to-peer matrix.
// Usage: gpu_pcie_p2p_check [reps]   (all visible GPUs; sequential, then all-GPU-concurrent H2D)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2);} } while (0)

__global__ void fill(uint32_t *p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}
__global__ void check(const uint32_t *p, size_t n, uint32_t seed, unsigned long long *err) {
    unsigned long long e = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) e += (p[i] != ((uint32_t)(i * 2654435761u) ^ seed));
    if (e) atomicAdd(err, e);
}
// deterministic integer LCG chain: exact comparison vs CPU
__global__ void lcg(uint64_t *out, int iters) {
    uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x + 1;
    for (int i = 0; i < iters; i++) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    out[blockIdx.x * (size_t)blockDim.x + threadIdx.x] = x;
}
// float FMA chain compared against CPU within tolerance
__global__ void fmak(float *out, int iters) {
    float a = 1.0f + (threadIdx.x % 7) * 0.01f, b = 0.5f, c = 0.001f * (blockIdx.x % 5);
    for (int i = 0; i < iters; i++) { b = fmaf(a, b, c); b = b > 100.f ? b * 0.01f : b; }
    out[blockIdx.x * (size_t)blockDim.x + threadIdx.x] = b;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 10;
    int n; CK(cudaGetDeviceCount(&n));
    const size_t BYTES = 512ull << 20, N = BYTES / 4;
    printf("devices=%d reps=%d buffer=%zu MiB\n", n, reps, BYTES >> 20);
    int fails = 0;
    uint32_t *h; CK(cudaMallocHost(&h, BYTES));
    uint32_t *h2; CK(cudaMallocHost(&h2, BYTES));
    for (size_t i = 0; i < N; i++) h[i] = (uint32_t)(i * 2654435761u) ^ 0x1234u;
    for (int d = 0; d < n; d++) {
        CK(cudaSetDevice(d));
        cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, d));
        uint32_t *g; CK(cudaMalloc(&g, BYTES));
        unsigned long long *derr; CK(cudaMallocManaged(&derr, 8)); *derr = 0;
        double t0 = now(); for (int r = 0; r < reps; r++) CK(cudaMemcpy(g, h, BYTES, cudaMemcpyHostToDevice)); double h2d = reps * (double)BYTES / (now() - t0) / 1e9;
        check<<<1024, 256>>>(g, N, 0x1234u, derr); CK(cudaDeviceSynchronize());
        unsigned long long e1 = *derr;
        CK(cudaMemset(h2, 0, BYTES));
        t0 = now(); for (int r = 0; r < reps; r++) CK(cudaMemcpy(h2, g, BYTES, cudaMemcpyDeviceToHost)); double d2h = reps * (double)BYTES / (now() - t0) / 1e9;
        unsigned long long e2 = 0; for (size_t i = 0; i < N; i++) e2 += (h2[i] != h[i]);
        // compute checks
        int blocks = 2048, th = 256; uint64_t *o64; CK(cudaMalloc(&o64, (size_t)blocks * th * 8));
        lcg<<<blocks, th>>>(o64, 20000); CK(cudaDeviceSynchronize());
        std::vector<uint64_t> r64(1024); CK(cudaMemcpy(r64.data(), o64, 1024 * 8, cudaMemcpyDeviceToHost));
        unsigned long long ce = 0;
        for (int t = 0; t < 1024; t++) { uint64_t x = t + 1; for (int i = 0; i < 20000; i++) x = x * 6364136223846793005ULL + 1442695040888963407ULL; ce += (x != r64[t]); }
        float *of; CK(cudaMalloc(&of, (size_t)blocks * th * 4));
        fmak<<<blocks, th>>>(of, 50000); CK(cudaDeviceSynchronize());
        std::vector<float> rf(256 * 3); CK(cudaMemcpy(rf.data(), of, 256 * 3 * 4, cudaMemcpyDeviceToHost));
        unsigned long long fe = 0;
        for (int b = 0; b < 3; b++) for (int t = 0; t < 256; t++) {
            float a = 1.0f + (t % 7) * 0.01f, bb = 0.5f, c = 0.001f * (b % 5);
            for (int i = 0; i < 50000; i++) { bb = fmaf(a, bb, c); bb = bb > 100.f ? bb * 0.01f : bb; }
            if (fabsf(bb - rf[b * 256 + t]) > 1e-3f * fmaxf(1.f, fabsf(bb))) fe++;
        }
        bool ok = !e1 && !e2 && !ce && !fe;
        if (!ok) fails++;
        printf("GPU%d %s sm_%d%d H2D=%.2f GB/s D2H=%.2f GB/s transfer_errors(H2D=%llu,D2H=%llu) compute_errors(int=%llu,fp32=%llu) => %s\n",
               d, pr.name, pr.major, pr.minor, h2d, d2h, e1, e2, ce, fe, ok ? "PASS" : "FAIL");
        cudaFree(g); cudaFree(o64); cudaFree(of); cudaFree(derr);
    }
    // concurrent H2D from all GPUs (shared host root complex)
    {
        std::vector<uint32_t *> g(n); std::vector<cudaStream_t> s(n);
        for (int d = 0; d < n; d++) { CK(cudaSetDevice(d)); CK(cudaMalloc(&g[d], BYTES)); CK(cudaStreamCreate(&s[d])); }
        double t0 = now();
        for (int r = 0; r < reps; r++) for (int d = 0; d < n; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpyAsync(g[d], h, BYTES, cudaMemcpyHostToDevice, s[d])); }
        for (int d = 0; d < n; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(s[d])); }
        double agg = (double)n * reps * BYTES / (now() - t0) / 1e9;
        printf("concurrent H2D aggregate (all %d GPUs) = %.2f GB/s\n", n, agg);
        for (int d = 0; d < n; d++) { CK(cudaSetDevice(d)); cudaFree(g[d]); }
    }
    // P2P matrix + peer copy (verified)
    printf("P2P access matrix (row can access col):\n");
    for (int i = 0; i < n; i++) { printf("  GPU%d:", i); for (int j = 0; j < n; j++) { int c = 0; if (i != j) CK(cudaDeviceCanAccessPeer(&c, i, j)); printf(" %s", i == j ? "X" : (c ? "YES" : "no")); } printf("\n"); }
    printf("Device-to-device copy (cudaMemcpyPeer; staged through host when P2P unavailable):\n");
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (i != j) {
        uint32_t *a, *b; unsigned long long *derr;
        CK(cudaSetDevice(i)); CK(cudaMalloc(&a, BYTES)); fill<<<1024, 256>>>(a, N, 0xBEEFu + i); CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(j)); CK(cudaMalloc(&b, BYTES)); CK(cudaMallocManaged(&derr, 8)); *derr = 0;
        double t0 = now(); for (int r = 0; r < reps; r++) CK(cudaMemcpyPeer(b, j, a, i, BYTES)); double bw = reps * (double)BYTES / (now() - t0) / 1e9;
        check<<<1024, 256>>>(b, N, 0xBEEFu + i, derr); CK(cudaDeviceSynchronize());
        printf("  GPU%d -> GPU%d: %.2f GB/s errors=%llu %s\n", i, j, bw, *derr, *derr ? "FAIL" : "PASS");
        if (*derr) fails++;
        cudaFree(a); cudaFree(b); cudaFree(derr);
    }
    printf("RESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
