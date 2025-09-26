#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "kernel.cu"

static bool read_raw_float(const std::string& path, std::vector<float>& v, size_t expected) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs)
        return false;
    v.resize(expected);
    ifs.read(reinterpret_cast<char*>(v.data()), expected * sizeof(float));
    return true;
}

static bool write_raw_float(const std::string& path, const float* data, size_t count) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs)
        return false;
    ofs.write(reinterpret_cast<const char*>(data), count * sizeof(float));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " out_dir" << std::endl;
        return 1;
    }
    std::string out_dir = argv[1];

    int M = atoi(argv[2]);
    int K = atoi(argv[3]);
    int N = atoi(argv[4]);

    size_t sizeA = (size_t)M * K;
    size_t sizeB = (size_t)K * N;
    size_t sizeC = (size_t)M * N;

    std::vector<float> A, B, C(sizeC);
    if (!read_raw_float(out_dir + "/A.bin", A, sizeA)) {
        std::cerr << "read A.bin error" << std::endl;
        return 3;
    }
    if (!read_raw_float(out_dir + "/B.bin", B, sizeB)) {
        std::cerr << "read B.bin error" << std::endl;
        return 4;
    }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, sizeA * sizeof(float));
    cudaMalloc(&dB, sizeB * sizeof(float));
    cudaMalloc(&dC, sizeC * sizeof(float));

    cudaMemcpy(dA, A.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_tensor_core_mixed_precision<<<grid, block>>>(dA, dB, dC, M, K, N);
    cudaDeviceSynchronize();

    cudaMemcpy(C.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost);

    if (!write_raw_float(out_dir + "/kernel_c.bin", C.data(), sizeC)) {
        std::cerr << "write kernel_c.bin error" << std::endl;
        return 5;
    }

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;
}