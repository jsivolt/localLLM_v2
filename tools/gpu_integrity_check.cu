// VRAM integrity test (written for this host; modelled on the "gpu_integrity_check" concept).
// Usage: gpu_integrity_check <device> [passes] [reserve_MiB] [hold_seconds]
// For every pass it allocates the whole free VRAM (minus reserve) as several chunk
// layouts, writes a data pattern, optionally waits, then verifies on device with
// atomic error counting, and re-verifies a second time (read-stability).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <unistd.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2);} } while (0)

enum Pat { P_ZERO, P_ONES, P_AA, P_55, P_ADDR, P_NADDR, P_RAND, P_WALK1, P_WALK0, P_CHECKER32, P_COUNT };
static const char *PN[] = {"all-0", "all-1", "0xAA", "0x55", "addr", "~addr", "random", "walking-1", "walking-0", "checker32"};

__device__ __forceinline__ uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ uint64_t expected(int pat, uint64_t idx, uint64_t seed) {
    switch (pat) {
        case P_ZERO: return 0ULL;
        case P_ONES: return ~0ULL;
        case P_AA: return 0xAAAAAAAAAAAAAAAAULL;
        case P_55: return 0x5555555555555555ULL;
        case P_ADDR: return idx * 0x9E3779B97F4A7C15ULL + seed;
        case P_NADDR: return ~(idx * 0x9E3779B97F4A7C15ULL + seed);
        case P_RAND: return mix(idx ^ seed);
        case P_WALK1: { uint64_t b = 1ULL << (idx & 63); return b; }
        case P_WALK0: { uint64_t b = 1ULL << (idx & 63); return ~b; }
        default: return (idx & 1) ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;
    }
}
__global__ void fill(uint64_t *p, uint64_t n, int pat, uint64_t seed) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        p[i] = expected(pat, i, seed);
}
__global__ void check(const uint64_t *p, uint64_t n, int pat, uint64_t seed, unsigned long long *errs, unsigned long long *first) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t v = p[i], e = expected(pat, i, seed);
        if (v != e) {
            unsigned long long old = atomicAdd(errs, 1ULL);
            if (old < 4) first[old] = i;
        }
    }
}

int main(int argc, char **argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    int passes = argc > 2 ? atoi(argv[2]) : 1;
    size_t reserve = (argc > 3 ? atoll(argv[3]) : 512) << 20;
    int hold = argc > 4 ? atoi(argv[4]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
    char bus[32]; CK(cudaDeviceGetPCIBusId(bus, 32, dev));
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    printf("GPU%d %s bus=%s total=%.0f MiB free=%.0f MiB reserve=%zu MiB passes=%d hold=%ds\n", dev, pr.name, bus,
           tot / 1048576.0, fr / 1048576.0, reserve >> 20, passes, hold);
    fflush(stdout);
    unsigned long long *d_err, *d_first; CK(cudaMalloc(&d_err, 8)); CK(cudaMalloc(&d_first, 32));
    // chunk layouts (MiB); 0 = single largest allocation
    std::vector<size_t> layouts = {64, 256, 1024, 2048, 0};
    unsigned long long total_errs = 0, total_bytes_verified = 0;
    int blocks = pr.multiProcessorCount * 8;
    for (int pass = 0; pass < passes; pass++) {
        size_t chunk_mib = layouts[pass % layouts.size()];
        CK(cudaMemGetInfo(&fr, &tot));
        size_t budget = fr > reserve ? fr - reserve : 0;
        std::vector<std::pair<void *, size_t>> bufs;
        size_t want = chunk_mib ? (chunk_mib << 20) : budget;
        size_t got = 0;
        while (got + (1 << 20) <= budget) {
            size_t sz = want < budget - got ? want : budget - got;
            sz &= ~(size_t)((1 << 20) - 1);
            void *p = nullptr;
            cudaError_t e = cudaMalloc(&p, sz);
            if (e != cudaSuccess) { cudaGetLastError(); if (chunk_mib == 0 && want > (64u << 20)) { want = sz / 2; continue; } break; }
            bufs.push_back({p, sz}); got += sz;
        }
        printf("pass %d: chunk=%s, allocated %.0f MiB in %zu buffers (%.1f%% of total)\n", pass + 1,
               chunk_mib ? std::to_string(chunk_mib).c_str() : "max", got / 1048576.0, bufs.size(), 100.0 * got / tot);
        fflush(stdout);
        unsigned long long pass_errs = 0;
        for (int pat = 0; pat < P_COUNT; pat++) {
            uint64_t seed = 0x1234567ULL * (pass + 1) + pat * 77;
            for (size_t b = 0; b < bufs.size(); b++) {
                uint64_t n = bufs[b].second / 8;
                fill<<<blocks, 256>>>((uint64_t *)bufs[b].first, n, pat, seed + b);
            }
            CK(cudaDeviceSynchronize());
            if (hold) sleep(hold);
            for (int rd = 0; rd < 2; rd++) {
                CK(cudaMemset(d_err, 0, 8)); CK(cudaMemset(d_first, 0, 32));
                for (size_t b = 0; b < bufs.size(); b++) {
                    uint64_t n = bufs[b].second / 8;
                    check<<<blocks, 256>>>((uint64_t *)bufs[b].first, n, pat, seed + b, d_err, d_first);
                }
                CK(cudaDeviceSynchronize());
                unsigned long long e = 0, f[4]; CK(cudaMemcpy(&e, d_err, 8, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(f, d_first, 32, cudaMemcpyDeviceToHost));
                total_bytes_verified += got;
                if (e) { printf("  ERROR pattern=%s read=%d errors=%llu first_idx=%llu,%llu,%llu,%llu\n", PN[pat], rd, e, f[0], f[1], f[2], f[3]); pass_errs += e; }
            }
        }
        // host readback spot check: one 64 MiB window of the first buffer with random pattern
        if (!bufs.empty()) {
            size_t win = std::min<size_t>(bufs[0].second, 64u << 20);
            std::vector<uint64_t> h(win / 8);
            fill<<<blocks, 256>>>((uint64_t *)bufs[0].first, win / 8, P_RAND, 99 + pass);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h.data(), bufs[0].first, win, cudaMemcpyDeviceToHost));
            unsigned long long he = 0;
            for (size_t i = 0; i < h.size(); i++) {
                uint64_t x = i ^ (99 + pass); x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
                if (h[i] != x) he++;
            }
            if (he) printf("  HOST READBACK ERRORS: %llu\n", he);
            pass_errs += he;
        }
        printf("pass %d done: errors=%llu\n", pass + 1, pass_errs);
        fflush(stdout);
        total_errs += pass_errs;
        for (auto &b : bufs) cudaFree(b.first);
    }
    printf("RESULT GPU%d: total_errors=%llu verified=%.1f GiB => %s\n", dev, total_errs, total_bytes_verified / 1073741824.0,
           total_errs ? "FAIL" : "PASS");
    return total_errs ? 1 : 0;
}
