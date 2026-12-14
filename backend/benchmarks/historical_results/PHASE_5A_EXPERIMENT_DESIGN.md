# PIXELFORGE — PHASE 5A: ZERO-COPY EXPERIMENT DESIGN & PROTOCOL

**Author**: Antigravity Autonomous Research Agent  
**Date**: November 22, 2026  
**Status**: Authoritative Experimental Protocol  
**Target Hardware**: Intel Core (Alder Lake / Raptor Lake) CPU + Intel(R) UHD Graphics (OpenCL 3.0 NEO)  

---

## 1. Research Objectives

The central research question of Phase 5 is:
> *Does eliminating host-device memory copying through unified memory zero-copy mechanisms (`CL_MEM_USE_HOST_PTR`, `CL_MEM_ALLOC_HOST_PTR`) or amortizing buffer allocations (Buffer Reuse) improve GPU end-to-end execution throughput and lower the CPU/GPU crossover threshold on integrated architectures?*

Phase 5A formalizes the experimental design, testing methodology, correctness verifications, and execution protocol to ensure that all Phase 5B benchmarks are strictly controlled, statistically sound, and directly comparable to the Phase 4C baseline.

---

## 2. Formal Testable Hypotheses

- **Hypothesis 1 (H1 — Transfer Overhead Reduction)**:  
  Host-accessible allocations (`CL_MEM_ALLOC_HOST_PTR`) will reduce effective data transfer time on unified memory hardware compared to explicit `cl.enqueue_copy` transfers by eliminating redundant staging memory buffers.

- **Hypothesis 2 (H2 — Allocation Overhead Amortization)**:  
  Persistent buffer reuse will eliminate driver buffer allocation latency from the repetition loop, significantly reducing unexplained residual latency without altering physical memory bus traffic.

- **Hypothesis 3 (H3 — Physical Zero-Copy via Aligned Host Memory)**:  
  Strictly aligned host memory buffers (`CL_MEM_USE_HOST_PTR` with 128-byte base address alignment) will enable physical zero-copy on Intel UHD Graphics, eliminating both host-to-device and device-to-host transfer durations from the execution pipeline.

- **Hypothesis 4 (H4 — Workload Scale Sensitivity)**:  
  The relative benefit of zero-copy memory management will scale with image resolution: small images ($256 \times 256$) will benefit predominantly from allocation overhead removal, while large images ($2040 \times 1356$) will benefit predominantly from bandwidth saturation relief.

- **Hypothesis 5 (H5 — Arithmetic Intensity Divergence)**:  
  Memory-bound kernels with low arithmetic intensity (Color Conversion, Gamma Correction) will exhibit greater end-to-end speedups under zero-copy than compute-bound kernels (Bilateral Filter, CIEDE2000), where kernel compute time dominates total latency.

---

## 3. Controlled Experimental Matrix

To maintain rigorous comparability with Phase 4C, the Phase 5 experimental matrix preserves the exact image targets, dimensions, kernel implementations, and parameters:

### 3.1 Authoritative Image Targets
1. **Procedural Synthetic**: $256 \times 256$ (Square, Procedural RGB gradient)
2. **Kodak `kodim01`**: $768 \times 512$ (Landscape, Kodak PhotoCD)
3. **Kodak `kodim02`**: $768 \times 512$ (Landscape, Kodak PhotoCD)
4. **Kodak `kodim03`**: $768 \times 512$ (Landscape, Kodak PhotoCD)
5. **DIV2K `0806`**: $2040 \times 1356$ (Landscape, 2K High Resolution)
6. **DIV2K `0834`**: $2040 \times 1356$ (Landscape, 2K High Resolution)
7. **DIV2K `0887`**: $2040 \times 1356$ (Landscape, 2K High Resolution)

### 3.2 Fixed Kernel Parameters
- **Color Conversion**: ITU-R BT.601 ($0.299R + 0.587G + 0.114B$), packed RGB $\rightarrow$ Grayscale uint8.
- **Gamma Correction**: Power-law transform with $\gamma = 2.2$.
- **Gaussian Blur**: Separable 2D Gaussian filter, $5 \times 5$ window, $\sigma = 1.0$, clamped borders.
- **Sharpening**: 5-point discrete Laplacian filter, $3 \times 3$ window, $\sigma = 1.0$, clamped borders.
- **Bilateral Filter**: Non-linear edge-preserving filter, $5 \times 5$ window, $\sigma_{\text{spatial}} = 3.0, \sigma_{\text{range}} = 0.1$.
- **CIEDE2000**: CIE $\Delta E^*_{00}$ perceptual difference map between baseline and modified test image.
- **Gamut Mapping**: Chroma compression mapping into sRGB gamut boundary.

---

## 4. Evaluated Memory Strategies in Phase 5B

```
┌────────────────────────────────────────────────────────────────────────┐
│                        EVALUATED STRATEGIES                            │
├────────────────────────┬────────────────────────┬──────────────────────┤
│ Strategy A (Control)   │ Conventional Buffers   │ Baseline cl_mem copy │
│ Strategy B             │ CL_MEM_ALLOC_HOST_PTR  │ Pinned Host Mapping  │
│ Strategy C             │ CL_MEM_USE_HOST_PTR    │ Aligned Zero-Copy    │
│ Strategy D             │ Coarse-Grain SVM       │ Unified Virtual Addr │
│ Strategy E             │ Persistent Reuse       │ Amortized Allocation │
└────────────────────────┴────────────────────────┴──────────────────────┘
```

---

## 5. Timing Instrumentation & Boundary Protocol

Each experimental repetition must be recorded with separate, non-overlapping timers:

```
[--- t_host_alloc ---]
[--- t_buf_create ---]
  [--- t_h2d (OpenCL Event) ---]
    [--- t_kernel (OpenCL Event) ---]
      [--- t_d2h (OpenCL Event) ---]
[------------------------ t_wall_e2e ------------------------]
```

1. **Host Allocation ($T_{\text{host\_alloc}}$)**: Time spent allocating NumPy arrays or aligned memory slices.
2. **Buffer Creation ($T_{\text{buf\_create}}$)**: Latency of calling `cl.Buffer(...)`, `cl.SVMAllocation()`, or mapping buffers.
3. **H2D Transfer ($T_{\text{h2d}}$)**: Pure OpenCL event time $(evt_{\text{h2d}}.profile.end - evt_{\text{h2d}}.profile.start) / 10^6$ ms.
4. **Kernel Compute ($T_{\text{kernel}}$)**: Pure OpenCL event time $(evt_{\text{kernel}}.profile.end - evt_{\text{kernel}}.profile.start) / 10^6$ ms.
5. **D2H Transfer ($T_{\text{d2h}}$)**: Pure OpenCL event time $(evt_{\text{d2h}}.profile.end - evt_{\text{d2h}}.profile.start) / 10^6$ ms.
6. **End-to-End ($T_{\text{e2e}}$)**: Total wall-clock time measured via `time.perf_counter()`.
7. **Residual Overhead ($T_{\text{residual}}$)**: $T_{\text{e2e}} - (T_{\text{h2d}} + T_{\text{kernel}} + T_{\text{d2h}})$.

### Repetition Protocol
- **Warmup Iterations**: 5 unmeasured warmup iterations to prime instruction caches and OpenCL driver command buffers.
- **Measurement Iterations**: 30 independent timed repetitions.
- **Summary Metrics**: Median, Mean, Standard Deviation, Min, Max, and Coefficient of Variation ($CV = \sigma / \mu$).

---

## 6. Output Correctness & Verification Criteria

A memory optimization is strictly invalid if it violates numerical correctness. Every memory strategy in Phase 5B must be verified against the golden CPU scalar output:

| Metric | Threshold for Integer Kernels | Threshold for Floating-Point Kernels |
| :--- | :---: | :---: |
| **Max Absolute Error (MaxAE)** | $\le 1.0\text{ LSB}$ | $\le 1.0 \times 10^{-4}$ |
| **Mean Absolute Error (MAE)** | $\le 0.05\text{ LSB}$ | $\le 1.0 \times 10^{-5}$ |
| **Peak Signal-to-Noise Ratio (PSNR)** | $\ge 50.0\text{ dB}$ | $\ge 60.0\text{ dB}$ |
| **NaN / Inf Detections** | 0 detected | 0 detected |
| **Boundary Clamping** | Identical border pixels | Identical border pixels |

---

## 7. Recommended Phase 5B Implementation Sequence

To minimize risk and isolate compounding variables, Phase 5B should execute in five sequential stages:

```mermaid
flowchart LR
    S1["Stage 1: Strategy E<br/>(Buffer Reuse)"] --> S2["Stage 2: Strategy C<br/>(USE_HOST_PTR)"]
    S2 --> S3["Stage 3: Strategy B<br/>(ALLOC_HOST_PTR)"]
    S3 --> S4["Stage 4: Strategy D<br/>(Coarse SVM)"]
    S4 --> S5["Stage 5: Full Matrix<br/>& Crossover"]
```

1. **Stage 1 (Strategy E — Persistent Buffer Reuse)**: Pre-allocate buffers and measure the reduction in residual overhead. Low risk, validates allocation overhead hypothesis.
2. **Stage 2 (Strategy C — Aligned `CL_MEM_USE_HOST_PTR`)**: Implement 128-byte aligned host memory allocation and verify physical zero-copy. Highest potential performance impact on integrated GPU.
3. **Stage 3 (Strategy B — `CL_MEM_ALLOC_HOST_PTR`)**: Implement pinned memory mapping/unmapping.
4. **Stage 4 (Stage 4 — Coarse-Grain SVM)**: Implement experimental coarse-grain SVM within PyOpenCL capabilities.
5. **Stage 5 (Cross-Strategy Matrix & Crossover Re-evaluation)**: Run the full 42-workload matrix across all validated strategies and update the CPU AVX2 vs GPU OpenCL crossover curves.
