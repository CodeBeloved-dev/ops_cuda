#!/usr/bin/env python3
import torch
import argparse
import os

def write_raw(path, tensor: torch.Tensor):
    tensor.contiguous().cpu().numpy().astype("float32").tofile(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str)
    p.add_argument("--M", type=int, required=True)
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--N", type=int, required=True)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    M, K, N = args.M, args.K, args.N
    A = torch.randn(M, K, dtype=torch.float32)
    B = torch.randn(K, N, dtype=torch.float32)
    C = A @ B

    write_raw(os.path.join(args.out_dir, "A.bin"), A)
    write_raw(os.path.join(args.out_dir, "B.bin"), B)
    write_raw(os.path.join(args.out_dir, "C.bin"), C)

    print(f"Generated M={M},K={K},N={N} into {args.out_dir}")

if __name__ == "__main__":
    main()
