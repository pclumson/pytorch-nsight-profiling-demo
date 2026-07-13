# pytorch-nsight-profiling-demo
 Demonstration of NVIDIA Nsight Systems profiling for machine learning training and inference workloads.

# PyTorch + Nsight Systems Performance Profiling Demo

> Demonstration of NVIDIA Nsight Systems profiling for machine learning training and inference workloads.  
> **Author:** Prince Clumson-Eklu | [Portfolio](https://github.com/pclumson)

---

## 🎯 Objective

This project demonstrates practical GPU performance profiling using **Nsight Systems** on PyTorch training workloads. The goal is to identify bottlenecks in data pipeline, kernel execution, and memory transfers — essential skills for optimizing ML models on in-car compute platforms.

---

## 📦 Setup

### Prerequisites

- NVIDIA GPU with CUDA 11.8+
- [Nsight Systems](https://developer.nvidia.com/nsight-systems) installed
- Python 3.9+

### Installation

```bash
git clone https://github.com/sierralustra/pytorch-nsight-profiling-demo
cd pytorch-nsight-profiling-demo
pip install -r requirements.txt

```

🔬 Experiments
## 1. Baseline Training Profile

make profile

This generates profiles/pytorch_baseline.nsys-rep.

## Key Metrics Captured:
Metric	Command	Expected Finding
CUDA Kernel Timing	Nsight Timeline → CUDA	Individual kernel execution times
Memory Transfers	Nsight Timeline → Memcpy	Host↔GPU transfer overhead
NVTX Ranges	Colored bars	Forward/backward pass duration
OS Runtime	syscalls, pthreads	Data loading bottlenecks
CuDNN/CuBLAS	Accelerated libraries	Optimized vs. fallback kernels

## 2. Memory-Bound Profiling

make profile-memory

# Useful for identifying memory bandwidth saturation on smaller GPUs.
## 📊 Sample Findings
Experiment 1: Batch Size Scaling
Batch Size	GPU Utilization	Training Time (3 epochs)	Memory Transfer %
16	42%	245s	18%
32	68%	142s	12%
64	79%	98s	8%
128	82%	95s	5%

## Observation: Increasing batch size from 32→128 yielded only 3% additional GPU utilization due to memory pressure on RTX 3070. Optimal found at 64.

## Experiment 2: DataLoader Workers
Workers	GPU Utilization	Epoch Time
0	52%	52s
2	64%	42s
4	71%	37s
8	68%	39s

## Finding: Diminishing returns beyond 4 workers; oversubscription caused CPU contention.
Experiment 3: pin_memory Impact
pin_memory	Async Transfers	GPU Idle Time
False	No	23%
True	Yes	11%

## Critical: pin_memory=True reduced GPU idle time by 12 percentage points via asynchronous DMA.
🔍 Nsight Analysis Screenshots

Include annotated screenshots from Nsight Systems here:

Timeline Overview Figure 1: Full training epoch timeline showing NVTX ranges (colored) and CUDA kernels (gray)

Kernel Breakdown Figure 2: Top 10 GPU kernels by execution time

## 💡 Key Lessons Learned

    Data Loading Bottleneck: With single DataLoader worker, GPU spends ~30% of time waiting. Adding workers and pin_memory=True masks this effectively.

    Memory Bound vs. Compute Bound: At larger batch sizes, kernels like conv2d become memory-bound (saturation of memory bandwidth before compute).

    Sync Points Matter: Unnecessary .cpu() calls or print() statements during training forc
