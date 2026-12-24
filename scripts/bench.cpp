// Times the linalg.matmul kernel `matmul_kernel` (C += A * B) from two PTX/cubin
// files and checks both against a CPU reference. C rows < M start at 0; rows >= M
// hold a sentinel and must stay untouched (masked store).
//
// Build: nvcc -O2 -o bench bench.cpp -lcuda
// Run:   ./bench a.ptx b.ptx M [reps=50]
#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

constexpr long kMA = 4100, kK = 512, kN = 256, kTN = kN / 8;
constexpr float kSentinel = -12345.0f;

static void check(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) {
    const char *msg = nullptr;
    cuGetErrorString(r, &msg);
    std::fprintf(stderr, "%s failed: %s\n", what, msg ? msg : "?");
    std::exit(1);
  }
}

static std::string readFile(const char *path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Result {
  double medianMs, minMs, meanMs, stddevMs;
  bool correct;
  double maxRelErr;
};

static Result run(const char *path, CUdeviceptr dA, CUdeviceptr dB,
                  CUdeviceptr dC, long M, const std::vector<float> &ref,
                  int reps) {
  std::string img = readFile(path);
  CUmodule mod;
  check(cuModuleLoadData(&mod, img.c_str()), "cuModuleLoadData");
  CUfunction fn;
  check(cuModuleGetFunction(&fn, mod, "matmul_kernel"), "cuModuleGetFunction");
  long long m = M;
  void *args[] = {&dA, &dB, &dC, &m};
  const unsigned block = 128;
  const long threads = ((kMA + 3) / 4) * kTN;
  const unsigned grid = (unsigned)((threads + block - 1) / block);

  std::vector<float> init(kMA * kN, kSentinel);
  for (long i = 0; i < M; ++i)
    for (long j = 0; j < kN; ++j)
      init[i * kN + j] = 0.0f; // linalg.matmul accumulates into C.
  check(cuMemcpyHtoD(dC, init.data(), init.size() * sizeof(float)), "HtoD C");
  check(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, args, nullptr),
        "cuLaunchKernel");
  check(cuCtxSynchronize(), "sync");
  std::vector<float> out(kMA * kN);
  check(cuMemcpyDtoH(out.data(), dC, out.size() * sizeof(float)), "DtoH C");
  bool ok = true;
  double maxRel = 0;
  for (long i = 0; i < kMA && ok; ++i)
    for (long j = 0; j < kN; ++j) {
      float o = out[i * kN + j];
      if (i >= M) {
        if (o != kSentinel) {
          ok = false;
          break;
        }
        continue;
      }
      float r = ref[i * kN + j];
      double rel = std::fabs(o - r) / std::max(1.0f, std::fabs(r));
      maxRel = std::max(maxRel, rel);
      if (rel > 1e-4) {
        ok = false;
        break;
      }
    }

  // Timed launches accumulate into C; the values are not checked any more, only time is.
  CUevent e0, e1;
  check(cuEventCreate(&e0, CU_EVENT_DEFAULT), "ev");
  check(cuEventCreate(&e1, CU_EVENT_DEFAULT), "ev");
  std::vector<double> ms;
  for (int r = 0; r < reps; ++r) {
    check(cuEventRecord(e0, nullptr), "rec");
    check(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, args,
                         nullptr),
          "launch");
    check(cuEventRecord(e1, nullptr), "rec");
    check(cuEventSynchronize(e1), "evsync");
    float t = 0;
    check(cuEventElapsedTime(&t, e0, e1), "elapsed");
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  double mean = 0, var = 0;
  for (double v : ms)
    mean += v;
  mean /= ms.size();
  for (double v : ms)
    var += (v - mean) * (v - mean);
  cuEventDestroy(e0);
  cuEventDestroy(e1);
  cuModuleUnload(mod);
  return {ms[ms.size() / 2], ms.front(), mean,
          ms.size() > 1 ? std::sqrt(var / (ms.size() - 1)) : 0.0, ok, maxRel};
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s a.ptx b.ptx M [reps=50]\n", argv[0]);
    return 1;
  }
  long M = std::atol(argv[3]);
  int reps = argc > 4 ? std::atoi(argv[4]) : 50;
  if (M < 1 || M > kMA) {
    std::fprintf(stderr, "M must be in [1, %ld]\n", kMA);
    return 1;
  }
  check(cuInit(0), "cuInit");
  CUdevice dev;
  check(cuDeviceGet(&dev, 0), "cuDeviceGet");
  CUcontext ctx;
  check(cuDevicePrimaryCtxRetain(&ctx, dev), "retain");
  check(cuCtxSetCurrent(ctx), "setcurrent");
  char name[256];
  cuDeviceGetName(name, sizeof(name), dev);

  std::vector<float> A(kMA * kK), B(kK * kN), ref(kMA * kN, 0.0f);
  for (long i = 0; i < kMA * kK; ++i)
    A[i] = (float)((i * 7) % 13) * 0.125f - 0.75f;
  for (long i = 0; i < kK * kN; ++i)
    B[i] = (float)((i * 5) % 11) * 0.25f - 1.25f;
  for (long i = 0; i < M; ++i)
    for (long k = 0; k < kK; ++k) {
      float a = A[i * kK + k];
      for (long j = 0; j < kN; ++j)
        ref[i * kN + j] += a * B[k * kN + j];
    }
  CUdeviceptr dA, dB, dC;
  check(cuMemAlloc(&dA, A.size() * 4), "alloc A");
  check(cuMemAlloc(&dB, B.size() * 4), "alloc B");
  check(cuMemAlloc(&dC, (size_t)kMA * kN * 4), "alloc C");
  check(cuMemcpyHtoD(dA, A.data(), A.size() * 4), "HtoD A");
  check(cuMemcpyHtoD(dB, B.data(), B.size() * 4), "HtoD B");

  std::printf("device: %s  M=%ld K=%ld N=%ld reps=%d\n", name, M, kK, kN, reps);
  Result a1 = run(argv[1], dA, dB, dC, M, ref, reps);
  Result b1 = run(argv[2], dA, dB, dC, M, ref, reps);
  Result b2 = run(argv[2], dA, dB, dC, M, ref, reps);
  Result a2 = run(argv[1], dA, dB, dC, M, ref, reps);
  auto csv = [&](const char *v, const char *f, int i, const Result &r) {
    std::printf("CSV,%s,%s,%d,%ld,%d,%.5f,%.5f,%.5f,%.5f,%d,%.2e\n", v, f, i, M,
                reps, r.medianMs, r.minMs, r.meanMs, r.stddevMs, r.correct,
                r.maxRelErr);
  };
  csv("a", argv[1], 1, a1);
  csv("b", argv[2], 1, b1);
  csv("b", argv[2], 2, b2);
  csv("a", argv[1], 2, a2);
  std::printf("a: median %.4f / %.4f ms correct=%d/%d | b: median %.4f / %.4f ms "
              "correct=%d/%d\n",
              a1.medianMs, a2.medianMs, a1.correct, a2.correct, b1.medianMs,
              b2.medianMs, b1.correct, b2.correct);
  cuMemFree(dA);
  cuMemFree(dB);
  cuMemFree(dC);
  cuDevicePrimaryCtxRelease(dev);
  return (a1.correct && a2.correct && b1.correct && b2.correct) ? 0 : 2;
}
