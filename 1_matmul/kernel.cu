#ifndef MATMUL_KERNEL_CU
#define MATMUL_KERNEL_CU

#define TILE 16

__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aRow = row;
        int aCol = t * TILE + threadIdx.x;
        if (aRow < M && aCol < K)
            sA[threadIdx.y][threadIdx.x] = A[aRow * K + aCol];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0f;

        int bRow = t * TILE + threadIdx.y;
        int bCol = col;
        if (bRow < K && bCol < N)
            sB[threadIdx.y][threadIdx.x] = B[bRow * N + bCol];
        else
            sB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int i = 0; i < TILE; ++i)
            acc += sA[threadIdx.y][i] * sB[i][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}

#endif