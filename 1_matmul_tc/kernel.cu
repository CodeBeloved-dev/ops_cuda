#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;
#define TILE 16 
__global__ void matmul_tensor_core_mixed_precision(const float* A, const float* B, float* C, int M, int K, int N) {
    // 共享内存 - 使用 half 类型存储分块
    __shared__ half sA[WMMA_M][WMMA_K];
    __shared__ half sB[WMMA_K][WMMA_N];
    
    // Warp 矩阵片段 - 使用 half 输入，float 累加
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
    
    // 初始化累加器
    wmma::fill_fragment(acc_frag, 0.0f);
    
    // 计算当前 warp 负责的输出块
    int warpM = (blockIdx.y * blockDim.y + threadIdx.y) / warpSize;
    int warpN = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 分块循环
    for (int t = 0; t < (K + WMMA_K - 1) / WMMA_K; ++t) {
        // 加载 A 的分块到共享内存（转换为 half）
        int aRow = warpM * WMMA_M + threadIdx.y % warpSize;
        int aCol = t * WMMA_K + threadIdx.x;
        if (aRow < M && aCol < K) {
            sA[threadIdx.y % warpSize][threadIdx.x] = __float2half(A[aRow * K + aCol]);
        } else {
            sA[threadIdx.y % warpSize][threadIdx.x] = __float2half(0.0f);
        }
        
        // 加载 B 的分块到共享内存（转换为 half）
        int bRow = t * WMMA_K + threadIdx.y % warpSize;
        int bCol = warpN * WMMA_N + threadIdx.x;
        if (bRow < K && bCol < N) {
            sB[threadIdx.y % warpSize][threadIdx.x] = __float2half(B[bRow * N + bCol]);
        } else {
            sB[threadIdx.y % warpSize][threadIdx.x] = __float2half(0.0f);
        }
        
        __syncthreads();
        
        // 使用 Tensor Core 进行混合精度计算
        wmma::load_matrix_sync(a_frag, &sA[0][0], WMMA_K);
        wmma::load_matrix_sync(b_frag, &sB[0][0], WMMA_N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        
        __syncthreads();
    }
    
    // 将结果存储回全局内存（float）
    int cRow = warpM * WMMA_M;
    int cCol = warpN * WMMA_N;
    if (cRow < M && cCol < N) {
        wmma::store_matrix_sync(&C[cRow * N + cCol], acc_frag, N, wmma::mem_row_major);
    }
}