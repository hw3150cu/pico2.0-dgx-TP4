// upbench: the prefill MoE's routed up kernel (k_moe_up_p) against its variants (PrefillTuning::upv).
//
//   UB_M=16384 UB_ROUNDS=9 UB_VARIANTS="1 2 3" UB_SEEDS=3 upbench
//
// Inputs: 384 experts of random MXFP4 w1/w3 with scales near production's (two values, 120 and 121, so
// that dsk::scale_code codes most groups as production does, plus a few raw groups), random e4m3
// activations with real-range scales, uniform routing over M rows (6 picks a row). Bucketing runs once;
// then each kernel writes h (fp8 [P][576], scales [P][18]) from the same buckets, and every variant's h
// is compared with production's byte for byte, for every seed (routes and weights). Timing: each
// kernel alone, captured in a graph, interleaved rounds, median (us), with the floor arithmetic.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

__global__ void k_fill(uint8_t* p, size_t n, uint32_t seed, uint8_t lo, uint8_t span, uint32_t raw_every) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed * 40503u;
    h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
    uint8_t v = (uint8_t)h;
    if (span) {
      v = (uint8_t)(lo + (h >> 8) % span);
      if (raw_every && (h >> 20) % raw_every == 0) v = (uint8_t)(lo - 3 + (h >> 4) % 7);  // an uncoded group
    } else {
      v = (uint8_t)(v & 0x77);  // e4m3 / e2m1 pairs without NaN
    }
    p[i] = v;
  }
}

uint8_t* fill(size_t n, uint32_t seed, uint8_t lo = 0, uint8_t span = 0, uint32_t raw_every = 0) {
  uint8_t* p;
  CUDA_CHECK(cudaMalloc(&p, n));
  k_fill<<<512, 256>>>(p, n, seed, lo, span, raw_every);
  CUDA_CHECK(cudaGetLastError());
  return p;
}

std::vector<int> routing(int M, int E, uint32_t seed) {
  uint64_t s = seed * 0x9E3779B97F4A7C15ull + 7;
  auto rnd = [&]() {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return s;
  };
  std::vector<int> idx((size_t)M * 6);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < 6; ++k) {
      int e;
      bool dup;
      do {
        e = (int)(rnd() % E), dup = false;
        for (int j = 0; j < k; ++j) dup = dup || idx[(size_t)m * 6 + j] == e;
      } while (dup);
      idx[(size_t)m * 6 + k] = e;
    }
  return idx;
}

std::vector<int> ints(const char* name, std::vector<int> d) {
  const char* e = getenv(name);
  if (!e) return d;
  std::vector<int> v;
  for (const char* p = e; *p;) {
    char* q;
    const long x = strtol(p, &q, 10);
    if (q == p) break;
    v.push_back((int)x), p = q;
  }
  return v;
}

}  // namespace

int main() {
  const int M = ints("UB_M", {16384})[0], rounds = ints("UB_ROUNDS", {9})[0], seeds = ints("UB_SEEDS", {3})[0];
  const std::vector<int> vars = ints("UB_VARIANTS", {1, 2, 3});
  const int E = 384, kD = 5120, kI = 576, P = M * 6;
  const size_t w13 = (size_t)kI * kD / 2, s13 = (size_t)kI * kD / 32;
  printf("upbench: M=%d (%d picks), %d experts, variants:", M, P, E);
  for (int v : vars) printf(" %d", v);
  printf("\n");

  uint8_t *w1 = fill(E * w13, 1), *w3 = fill(E * w13, 3), *s1 = fill(E * s13, 2, 120, 2, 64),
          *s3 = fill(E * s13, 4, 120, 2, 64);
  dsk::MoeWeights mw{};
  mw.w1 = w1, mw.w3 = w3, mw.s1 = s1, mw.s3 = s3;
  const size_t ncw = dsk::scale_code_words(E, kI, kD / 32);
  uint32_t* code;
  CUDA_CHECK(cudaMalloc(&code, 2 * ncw * 4));
  int b1, b3;
  const double f1 = dsk::scale_code(s1, E, kI, kD / 32, code, &b1, 0);
  const double f3 = dsk::scale_code(s3, E, kI, kD / 32, code + ncw, &b3, 0);
  mw.c1 = {code, (uint32_t)b1 * 0x01010101u};
  mw.c3 = {code + ncw, (uint32_t)b3 * 0x01010101u};
  printf("scale code: %.2f %% / %.2f %% of the groups coded\n", 100 * f1, 100 * f3);

  uint8_t* xq = fill((size_t)M * kD, 11);
  uint8_t* xs = fill((size_t)M * (kD / 32), 12, 119, 6);
  int* idx;
  float* wts;
  CUDA_CHECK(cudaMalloc(&idx, (size_t)P * 4));
  CUDA_CHECK(cudaMalloc(&wts, (size_t)P * 4));
  std::vector<float> hw(P);
  for (int i = 0; i < P; ++i) hw[i] = 0.05f + 0.01f * (i % 37);
  CUDA_CHECK(cudaMemcpy(wts, hw.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
  const size_t wsb = dsk::moe_prefill_workspace_bytes(M, E);
  void* ws;
  CUDA_CHECK(cudaMalloc(&ws, wsb));
  uint8_t *hq, *hs;
  dsk::moe_prefill_h(ws, M, E, &hq, &hs);
  float* y = nullptr;  // phases 1 and 4 write no y
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  printf("device memory: %.2f GiB of weights, %.2f GiB of workspace\n", 2.0 * E * (w13 + s13) / (1 << 30),
         wsb / double(1 << 30));

  // UB_PROD=1: production's DSGB10_PF_TUNE=hc,small,down (down_m 4096: tile order 1 and the down kernel by
  // column groups for chunks of 4096 rows or more), in the bucketing too
  dsk::PrefillTuning base;
  if (ints("UB_PROD", {0})[0]) base.down_m = 4096, base.gate_m = base.sh_m = base.small = 256;
  dsk::prefill_tuning(base);
  auto up = [&](int v, cudaStream_t s) {
    dsk::PrefillTuning t = base;
    t.upv = v;
    dsk::prefill_tuning(t);
    dsk::MoePCfg cfg;
    cfg.phases = 4;
    dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, y, s, cfg);
    dsk::prefill_tuning(base);
  };

  int bad = 0;
  std::vector<uint8_t> ref_q((size_t)P * kI), ref_s((size_t)P * (kI / 32)), got_q(ref_q.size()), got_s(ref_s.size());
  for (int sd = 0; sd < seeds; ++sd) {
    const std::vector<int> hi = routing(M, E, 100 + sd);
    CUDA_CHECK(cudaMemcpy(idx, hi.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
    if (sd) {  // other weights and activations too
      k_fill<<<512, 256>>>(w1, E * w13, 1 + 17 * sd, 0, 0, 0);
      k_fill<<<512, 256>>>(w3, E * w13, 3 + 17 * sd, 0, 0, 0);
      k_fill<<<512, 256>>>(xq, (size_t)M * kD, 11 + 17 * sd, 0, 0, 0);
    }
    dsk::MoePCfg cfg;
    cfg.phases = 1;
    dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, y, st, cfg);
    CUDA_CHECK(cudaMemsetAsync(hq, 0xA5, ref_q.size(), st));
    CUDA_CHECK(cudaMemsetAsync(hs, 0xA5, ref_s.size(), st));
    up(0, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(ref_q.data(), hq, ref_q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_s.data(), hs, ref_s.size(), cudaMemcpyDeviceToHost));
    for (int v : vars) {
      CUDA_CHECK(cudaMemsetAsync(hq, 0x5A, ref_q.size(), st));
      CUDA_CHECK(cudaMemsetAsync(hs, 0x5A, ref_s.size(), st));
      up(v, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(got_q.data(), hq, got_q.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(got_s.data(), hs, got_s.size(), cudaMemcpyDeviceToHost));
      size_t dq = 0, ds = 0, first = (size_t)-1;
      for (size_t i = 0; i < got_q.size(); ++i)
        if (got_q[i] != ref_q[i]) dq += 1, first = std::min(first, i);
      for (size_t i = 0; i < got_s.size(); ++i) ds += got_s[i] != ref_s[i];
      bad += dq || ds;
      printf("seed %d variant %d: h %s (%zu of %zu fp8 bytes, %zu of %zu scales differ", sd, v,
             dq || ds ? "DIFFERS" : "identical", dq, got_q.size(), ds, got_s.size());
      if (dq) printf("; first at pick %zu col %zu", first / kI, first % kI);
      printf(")\n");
    }
  }

  // timing on the last seed's buckets
  std::vector<int> all = {0};
  all.insert(all.end(), vars.begin(), vars.end());
  std::vector<cudaGraphExec_t> ex;
  for (int v : all) {
    up(v, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaGraph_t g;
    cudaGraphExec_t e;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    up(v, st);
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&e, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    ex.push_back(e);
  }
  // a buffer to flush L2 between launches (weights cold, as in a layer)
  uint8_t* flush;
  const size_t fb = 64 << 20;
  CUDA_CHECK(cudaMalloc(&flush, fb));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  std::vector<std::vector<double>> ts(all.size());
  for (int r = 0; r < rounds; ++r)
    for (size_t i = 0; i < all.size(); ++i) {
      CUDA_CHECK(cudaMemsetAsync(flush, r & 0xFF, fb, st));
      CUDA_CHECK(cudaEventRecord(a, st));
      CUDA_CHECK(cudaGraphLaunch(ex[i], st));
      CUDA_CHECK(cudaEventRecord(b, st));
      CUDA_CHECK(cudaEventSynchronize(b));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      ts[i].push_back(ms * 1000.0);
    }
  const double flops = 2.0 * P * 2.0 * kI * kD, bytes = 2.0 * E * (w13 + s13) + (double)M * kD;
  printf("\nrouted up, M=%d: median of %d interleaved rounds, L2 flushed before each (us)\n", M, rounds);
  for (size_t i = 0; i < all.size(); ++i) {
    auto& v = ts[i];
    std::sort(v.begin(), v.end());
    const double us = v[v.size() / 2];
    printf("  variant %d%-12s %9.1f us  (min %9.1f, max %9.1f)  %6.1f TFLOPS  %5.0f GB/s of weights+x once  x%.3f\n",
           all[i], all[i] ? "" : " (production)", us, v.front(), v.back(), flops / us / 1e6, bytes / us / 1e3,
           ts[0][ts[0].size() / 2] / us);
  }
  if (bad) printf("\nRESULT: %d variant/seed pairs DIFFER\n", bad);
  else printf("\nRESULT: all variants bitwise identical to production\n");
  return bad ? 1 : 0;
}
