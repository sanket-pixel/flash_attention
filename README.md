# Implementing FlashAttention from Scratch in CUDA

This repository contains a self-contained, from-scratch implementation of the FlashAttention algorithm in a single CUDA C++ file. The goal is to provide a clear, raw, and focused demonstration of the core concepts that make FlashAttention I/O-aware and significantly faster than standard attention implementations.

> **Achieved a 3.05x speedup** over a standard memory-intensive attention implementation for a sequence length of 4096 on an NVIDIA GPU.

## Core Concepts

This project directly compares two methods:

1.  **Baseline Attention:** The standard, straightforward implementation of self-attention. It explicitly constructs the large `N x N` attention matrix (`S = Q * K_t`) in the GPU's global memory (DRAM). This operation is memory-bound and becomes a major bottleneck for long sequences.

2.  **FlashAttention:** An I/O-aware implementation that avoids ever writing the full `N x N` attention matrix to DRAM. It works by:
    * Splitting the Q, K, and V matrices into smaller blocks (tiling).
    * Loading these blocks into the GPU's fast on-chip SRAM.
    * Performing the attention computation for each block and directly writing the final, smaller output block to DRAM.

By fusing the matrix multiplication and softmax operations and leveraging the memory hierarchy, FlashAttention significantly reduces the number of slow read/write operations to global memory.

## How to Use

The beauty of this project is its simplicity. All you need is the CUDA Toolkit and CMake.

### Prerequisites
* NVIDIA GPU
* CUDA Toolkit (11.x or later)
* CMake (3.18 or later)
* A C++ compiler (g++)

### Build & Run

```bash
# 1. Clone the repository
git clone [https://github.com/sanket-pixel/flash-attention.git](https://github.com/sanket-pixel/flash-attention.git)
cd flash-attention

# 2. Create a build directory
mkdir build && cd build

# 3. Configure with CMake and compile
cmake ..  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.1/bin/nvcc
make

# 4. Run the benchmark
./flashattention
```

### Project Philosophy
This project is intentionally kept within a single .cu file and a minimal CMakeLists.txt. The goal is to strip away all software engineering boilerplate and focus exclusively on the kernel-level algorithms. The code is meant to be read from top to bottom as a complete story: data initialization, the baseline implementation, the optimized FlashAttention kernel, and finally, the benchmarking harness that proves its effectiveness. It's a raw, focused look at the magic juice.
