#include <cuda_runtime.h>
#include <iostream>
#include <random>

#define N 4096
#define d 64
#define BLOCKSIZE 32
#define BENCHMARK_RUNS 20

void initialize_QKV(float *Q, float *K, float *V, int n, int dim) {
  const unsigned int seed = 42;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> distrib(-1.0f, 1.0f);

  for (int i = 0; i < n * dim; ++i) {
    Q[i] = distrib(gen);
    K[i] = distrib(gen);
    V[i] = distrib(gen);
  }
}

__global__ void transpose(float *A, float *At, int r, int c) {
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;
  if (row >= r || col >= c) {
    return;
  }
  At[col * r + row] = A[row * c + col];
}

__global__ void softmax_cuda(float *S, float *P, int n) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.0;
  if (index < n) {
    for (int i = 0; i < n; i++) {
      sum += exp(S[index * n + i]);
    }
    for (int i = 0; i < n; i++) {
      P[index * n + i] = exp(S[index * n + i]) / sum;
    }
  }
}

__global__ void tiled_matmul(float *A, float *B, float *C, int a, int n,
                             int b) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ float A_sub[BLOCKSIZE][BLOCKSIZE];
  __shared__ float B_sub[BLOCKSIZE][BLOCKSIZE];
  int n_tiles = (n + BLOCKSIZE - 1) / BLOCKSIZE;
  if (row < a && col < b) {
    float sum = 0.0f;
    for (int tile_id = 0; tile_id < n_tiles; tile_id++) {
      // copy data from DRAM to Shared memory
      for (int k = 0; k < BLOCKSIZE; k++) {
        if (tile_id * BLOCKSIZE + k < n) {
          A_sub[threadIdx.y][k] = A[row * n + tile_id * BLOCKSIZE + k];
          B_sub[k][threadIdx.x] = B[(tile_id * BLOCKSIZE + k) * b + col];
        }
        __syncthreads(); // this shared tile has its data copied over
      }
      // sum up sub row * sub col elements of this tile
      for (int k = 0; k < BLOCKSIZE; k++) {
        if (tile_id * BLOCKSIZE + k < n) {
          sum += A_sub[threadIdx.y][k] * B_sub[k][threadIdx.x];
        }
      }
      __syncthreads();
    }
    // copy over the data back to DRAM
    C[row * b + col] = sum;
  }
}

void attention_cuda_kernels_only(float *dQ, float *dK_t, float *dV, float *dO,
                                 float *dS_buffer, float *dP_buffer, int n,
                                 int dim) {
  int num_blocks_N = (n + BLOCKSIZE - 1) / BLOCKSIZE;
  int num_blocks_d = (dim + BLOCKSIZE - 1) / BLOCKSIZE;

  // S = Q.K_t (and scale)
  dim3 grid_dim_qk(num_blocks_N, num_blocks_N, 1);
  dim3 block_dim_qk(BLOCKSIZE, BLOCKSIZE, 1);
  tiled_matmul<<<grid_dim_qk, block_dim_qk>>>(dQ, dK_t, dS_buffer, n, dim, n);

  // P = softmax(S)
  dim3 grid_dim_p(num_blocks_N, 1, 1);
  dim3 block_dim_p(BLOCKSIZE, 1, 1);
  softmax_cuda<<<grid_dim_p, block_dim_p>>>(dS_buffer, dP_buffer, n);

  // O = PV
  dim3 grid_dim_pv(num_blocks_d, num_blocks_N, 1);
  dim3 block_dim_pv(BLOCKSIZE, BLOCKSIZE, 1);
  tiled_matmul<<<grid_dim_pv, block_dim_pv>>>(dP_buffer, dV, dO, n, n, dim);
}

__global__ void flash_attention(float *Q, float *K, float *V, float *O, int n,
                                int dim) {

  __shared__ float Kj[d][32];
  __shared__ float Qi[32][d];
  __shared__ float Vj[32][33];
  float mi = -1 * MAXFLOAT;
  float li = 0;
  float o_i = 0.0f;
  int iter_x_Q = dim / blockDim.x;
  for (int c = 0; c < iter_x_Q; c++) {
    Qi[threadIdx.y][c * blockDim.x + threadIdx.x] =
        Q[(blockIdx.y * blockDim.y + threadIdx.y) * dim +
          (c * blockDim.x + threadIdx.x)];
  }
  __syncthreads();
  int Bc = 32;
  int Tc = n / Bc;
  for (int j = 0; j < Tc; j++) {
    int iter_x_K = Bc / blockDim.x;
    int iter_y_K = dim / blockDim.y;
    for (int r = 0; r < iter_y_K; r++) {
      for (int c = 0; c < iter_x_K; c++) {
        Kj[r * blockDim.y + threadIdx.y][c * blockDim.x + threadIdx.x] =
            K[((r * blockDim.y + threadIdx.y) * n) + (j * Bc) +
              (c * blockDim.x + threadIdx.x)];
      }
    }
    __syncthreads();
    Vj[threadIdx.y][threadIdx.x] = V[(j * Bc + threadIdx.y) * dim +
                                     (blockIdx.x * blockDim.x + threadIdx.x)];
    __syncthreads();
    float thread_level_max = -1 * MAXFLOAT;
    float s_value = 0;
    for (int m = 0; m < dim; m++) {
      s_value += Qi[threadIdx.y][m] * Kj[m][threadIdx.x];
      thread_level_max = s_value;
    }
    unsigned int delta = 16;
    while (delta >= 1) {
      float value_from_partner =
          __shfl_down_sync(0xffffffff, thread_level_max, delta);
      thread_level_max = max(thread_level_max, value_from_partner);
      delta = delta / 2;
    }
    float m_ij = __shfl_sync(0xffffffff, thread_level_max, 0);
    float thread_level_l = 0.0f;
    float p_value = exp(s_value - m_ij);
    thread_level_l = thread_level_l + p_value;
    delta = 16;
    while (delta >= 1) {
      float value_from_partner =
          __shfl_down_sync(0xffffffff, thread_level_l, delta);
      thread_level_l = thread_level_l + value_from_partner;
      delta = delta / 2;
    }
    float l_ij = __shfl_sync(0xffffffff, thread_level_l, 0);
    float mi_new = max(mi, m_ij);
    float li_new = exp(mi - mi_new) * li + exp(m_ij - mi_new) * l_ij;
    float o_acc_partial = 0.0f;
    for (int k = 0; k < Bc; k++) {
      float p_k = __shfl_sync(0xffffffff, p_value, k);
      o_acc_partial += p_k * Vj[k][threadIdx.x];
    }
    __syncthreads();
    o_i = (1 / li_new) *
          (li * exp(mi - mi_new) * o_i + exp(m_ij - mi_new) * o_acc_partial);
    li = li_new;
    mi = mi_new;
  }
  int global_row = blockDim.y * blockIdx.y + threadIdx.y;
  int global_col = blockDim.x * blockIdx.x + threadIdx.x;
  O[global_row * dim + global_col] = o_i;
}

void verify_results(const float *baseline, const float *flash, int n, int dim) {
  const float epsilon = 1e-3f;
  int error_count = 0;
  float max_error = 0.0f;

  for (int i = 0; i < n * dim; ++i) {
    float diff = std::abs(baseline[i] - flash[i]);
    if (diff > max_error) {
      max_error = diff;
    }

    if (diff > epsilon) {
      error_count++;

      if (error_count < 10) {
        int row = i / dim;
        int col = i % dim;
        printf("Mismatch at (%d, %d): Baseline=%.6f, Flash=%.6f, Diff=%.6f\n",
               row, col, baseline[i], flash[i], diff);
      }
    }
  }

  std::cout << "\n--- Verification Summary ---" << std::endl;
  if (error_count == 0) {
    std::cout << "✅ Verification Successful!" << std::endl;
  } else {
    std::cout << "❌ Verification FAILED!" << std::endl;
    std::cout << "   Total mismatched elements: " << error_count << std::endl;
  }
  std::cout << "   Max error found: " << max_error << std::endl;
  std::cout << "--------------------------" << std::endl;
}

int main() {
  float *dQ, *dK, *dKt, *dV, *dO_flash, *dO_cuda;
  float *hQ, *hK, *hKt, *hV;
  float *hO_flash, *hO_cuda;
  float *dS_baseline_buffer, *dP_baseline_buffer;

  size_t q_bytes = sizeof(float) * N * d;
  hQ = static_cast<float *>(malloc(q_bytes));
  hK = static_cast<float *>(malloc(q_bytes));
  hV = static_cast<float *>(malloc(q_bytes));
  hKt = static_cast<float *>(malloc(q_bytes));
  hO_flash = static_cast<float *>(malloc(q_bytes));
  hO_cuda = static_cast<float *>(malloc(q_bytes));

  initialize_QKV(hQ, hK, hV, N, d);

  cudaMalloc(&dQ, q_bytes);
  cudaMalloc(&dK, q_bytes);
  cudaMalloc(&dKt, q_bytes);
  cudaMalloc(&dV, q_bytes);
  cudaMalloc(&dO_flash, q_bytes);
  cudaMalloc(&dO_cuda, q_bytes);

  size_t attention_bytes = sizeof(float) * N * N;
  cudaMalloc(&dS_baseline_buffer, attention_bytes);
  cudaMalloc(&dP_baseline_buffer, attention_bytes);

  cudaMemcpy(dQ, hQ, q_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dK, hK, q_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dV, hV, q_bytes, cudaMemcpyHostToDevice);

  dim3 block_dim(BLOCKSIZE, BLOCKSIZE, 1);
  size_t num_blocks_x = (d + block_dim.x - 1) / BLOCKSIZE;
  size_t num_blocks_y = (N + block_dim.y - 1) / BLOCKSIZE;
  dim3 grid_dim(num_blocks_x, num_blocks_y, 1);
  transpose<<<grid_dim, block_dim>>>(dK, dKt, N, d);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  float baseline_ms = 0, flash_ms = 0;

  std::cout << "Benchmarking Flash Attention implementation..." << std::endl;
  flash_attention<<<grid_dim, block_dim>>>(dQ, dKt, dV, dO_flash, N, d);
  cudaDeviceSynchronize();
  cudaEventRecord(start);
  for (int i = 0; i < BENCHMARK_RUNS; ++i) {
    flash_attention<<<grid_dim, block_dim>>>(dQ, dKt, dV, dO_flash, N, d);
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&flash_ms, start, stop);
  cudaMemcpy(hO_flash, dO_flash, q_bytes, cudaMemcpyDeviceToHost);

  std::cout << "Benchmarking baseline implementation..." << std::endl;
  attention_cuda_kernels_only(dQ, dKt, dV, dO_cuda, dS_baseline_buffer,
                              dP_baseline_buffer, N, d);
  cudaDeviceSynchronize();
  cudaEventRecord(start);
  for (int i = 0; i < BENCHMARK_RUNS; ++i) {
    attention_cuda_kernels_only(dQ, dKt, dV, dO_cuda, dS_baseline_buffer,
                                dP_baseline_buffer, N, d);
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&baseline_ms, start, stop);
  cudaMemcpy(hO_cuda, dO_cuda, q_bytes, cudaMemcpyDeviceToHost);

  verify_results(hO_cuda, hO_flash, N, d);

  std::cout << "\n--- Performance Summary ---" << std::endl;
  printf("Baseline Attention Average Time: %.4f ms\n",
         baseline_ms / BENCHMARK_RUNS);
  printf("Flash Attention Average Time:    %.4f ms\n",
         flash_ms / BENCHMARK_RUNS);
  if (flash_ms > 0) {
    printf("Speedup Factor:                %.2fx\n", baseline_ms / flash_ms);
  }
  std::cout << "---------------------------" << std::endl;
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  free(hQ);
  free(hK);
  free(hV);
  free(hO_cuda);
  free(hO_flash);
  cudaFree(dQ);
  cudaFree(dK);
  cudaFree(dKt);
  cudaFree(dV);
  cudaFree(dO_cuda);
  cudaFree(dO_flash);
  cudaFree(dS_baseline_buffer);
  cudaFree(dP_baseline_buffer);
  return 0;
}
