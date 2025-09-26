#!/usr/bin/env python3
import torch
import argparse
import os
import numpy as np

def read_bin(path, shape):
    tensor = torch.from_file(path, dtype=torch.float32).reshape(shape)
    return tensor

def read_dims(path):
    with open(path, 'r') as f:
        parts = f.read().strip().split()
        return int(parts[0]), int(parts[1]), int(parts[2])

def compare_tensors_fast(a, b, atol=1e-8, rtol=1e-5, max_display=10):
    """
    高性能张量对比函数
    
    Args:
        a, b: 要对比的张量
        atol: 绝对容忍度
        rtol: 相对容忍度  
        max_display: 最大显示差异数量
    """
    # 检查形状是否相同
    if a.shape != b.shape:
        print(f"形状不同: {a.shape} vs {b.shape}")
        return False
    
    # 使用torch.allclose进行快速整体检查
    if torch.allclose(a, b, atol=atol, rtol=rtol):
        print("PASS")
        return True
    
    # 计算差异掩码
    diff_mask = ~torch.isclose(a, b, atol=atol, rtol=rtol)
    
    # 统计差异数量
    diff_count = diff_mask.sum().item()
    total_elements = a.numel()
    
    print(f"✗ 发现差异: {diff_count}/{total_elements} 个元素 ({diff_count/total_elements*100:.2f}%)")
    
    if diff_count == 0:
        return True
    
    # 获取差异位置的索引
    diff_indices = torch.nonzero(diff_mask, as_tuple=True)
    
    # 限制显示的差异数量
    display_count = min(diff_count, max_display)
    
    print(f"\n前{display_count}个差异位置和值:")
    print("-" * 60)
    
    # 批量获取差异值（比循环索引更快）
    for i in range(display_count):
        idx = tuple(diff_indices[j][i] for j in range(len(diff_indices)))
        a_val = a[idx].item()
        b_val = b[idx].item()
        diff = abs(a_val - b_val)
        print(f"位置 {idx}: a={a_val:.6f}, b={b_val:.6f}, 差值={diff:.2e}")
    
    if diff_count > max_display:
        print(f"... 还有 {diff_count - max_display} 个差异未显示")
    
    return False

def load_tensor_from_bin(file_path, shape, dtype=torch.float32):
    """从二进制文件加载张量"""
    with open(file_path, 'rb') as f:
        # 读取二进制数据并转换为numpy数组
        data = np.frombuffer(f.read(), dtype=np.float32)
        # 转换为PyTorch张量并重塑形状
        tensor = torch.from_numpy(data).to(dtype).reshape(shape)
    return tensor

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    args = parser.parse_args()

    M, K, N = args.M, args.K, args.N 

    # PyTorch 读取 float32 bin 文件
    ref = load_tensor_from_bin(os.path.join(args.out_dir, 'C.bin'), (M, N))
    got = load_tensor_from_bin(os.path.join(args.out_dir, 'kernel_c.bin'), (M, N))
    got[0,0] = 1
    compare_tensors_fast(ref, got)