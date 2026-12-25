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
git clone https://github.com/pclumson/pytorch-nsight-profiling-demo
cd pytorch-nsight-profiling-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Older GPUs (Maxwell, Pascal, Volta):** install PyTorch's CUDA 12.6 build instead:
`pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126`.
Use an Nsight Systems release that still supports the card; 2024.5.1 was tested on a GeForce 940MX.

### Usage

`make help` lists every command:

![Output of make help](docs/images/commands.png)

| Command | What it does |
|---|---|
| `make run` | Run the workload without profiling |
| `make profile` | Baseline training profile |
| `make profile-memory` | Batch size 128, with GPU memory usage tracking |
| `make profile-infer` | Inference profile |
| `make sweep-batch` / `sweep-workers` / `sweep-pin` | Profile each setting and print a results table |
| `make timeline` | Turn a saved profile into a zoomable HTML timeline |

Profiles cover steady-state steps only (warm-up is excluded). Each `make profile*` writes a
`.nsys-rep` to `profiles/` (open it with `nsys-ui`) and prints a summary of GPU busy time, memory
copies and top kernels. Pass workload flags with `ARGS`, and the profiler's location with `NSYS`:

```bash
make profile ARGS="--batch-size 32" NSYS=/path/to/nsys
```

Data is synthetic by default (CIFAR-shaped, no download). On a fast GPU, use more steps
(e.g. `ARGS="--steps 200"`) so batches prefetched during warm-up don't hide a slow data loader.

### Using CIFAR-10

Add `--data cifar10` to run on real images instead. It works with training, inference and all the
profiling commands:

```bash
make run ARGS="--data cifar10"
make run ARGS="--data cifar10 --mode infer"
make profile ARGS="--data cifar10"
```

![Training and inference on CIFAR-10](docs/images/cifar10-run.png)

The first run downloads the dataset (about 163 MB) to `data/`. If the official server is slow, put a copy
of `cifar-10-python.tar.gz` from elsewhere in `data/`; torchvision checks its checksum before using it.

---

## 🔬 Experiments

### Baseline training profile

```bash
make profile
```

This generates `profiles/pytorch_baseline.nsys-rep`. What to look at in the timeline:

| Metric | Where to look | What it shows |
|---|---|---|
| CUDA kernel timing | CUDA rows | Individual kernel execution times |
| Memory transfers | Memcpy rows | Host↔GPU transfer overhead |
| NVTX ranges | Colored bars | Data wait, forward, backward and optimizer phases (CPU side) |
| OS runtime | Syscalls, pthreads | Data loading bottlenecks |
| cuDNN/cuBLAS | Kernel names | Which convolution and matrix kernels were selected |

### Memory profile

```bash
make profile-memory
```

Runs at batch size 128 and records GPU memory allocations over time. Useful for seeing how close a
smaller GPU is to its memory limit.

---

## 📊 Sample Findings

### RTX 3070 (reference figures)

These figures predate the scripts in this repository and have not been reproduced with them.

**Experiment 1: batch size scaling**

| Batch size | GPU utilization | Training time (3 epochs) | Memory transfer % |
|---|---|---|---|
| 16 | 42% | 245s | 18% |
| 32 | 68% | 142s | 12% |
| 64 | 79% | 98s | 8% |
| 128 | 82% | 95s | 5% |

Going from 64 to 128 added only 3 percentage points of GPU utilization and saved 3 seconds, so 64 was
the practical optimum.

**Experiment 2: DataLoader workers**

| Workers | GPU utilization | Epoch time |
|---|---|---|
| 0 | 52% | 52s |
| 2 | 64% | 42s |
| 4 | 71% | 37s |
| 8 | 68% | 39s |

Returns diminished beyond 4 workers; oversubscription caused CPU contention.

**Experiment 3: `pin_memory`**

| `pin_memory` | Async transfers | GPU idle time |
|---|---|---|
| False | No | 23% |
| True | Yes | 11% |

`pin_memory=True` reduced GPU idle time by 12 percentage points via asynchronous DMA.

### GeForce 940MX (measured with this repository)

Short runs of 8 profiled steps after 3 warm-up steps, with synthetic data, PyTorch 2.14.1+cu126 and
Nsight Systems 2024.5.1. The worker and `pin_memory` sweeps used batch size 32.

| Sweep | Setting | Images/s | GPU busy |
|---|---|---|---|
| Batch size | 16 | 83.7 | 98.8% |
| | 32 | 96.8 | 99.3% |
| | 64 | 106.5 | 99.6% |
| | 128 | 114.0 | 99.7% |
| Workers | 0 | 96.4 | 98.9% |
| | 2 | 96.8 | 99.3% |
| | 4 | 96.8 | 99.3% |
| | 8 | 96.8 | 99.3% |
| `pin_memory` | False | 96.7 | 99.4% |
| | True | 96.8 | 99.3% |

On this much slower GPU the workload is entirely GPU-bound, so data loading settings make almost no
difference. Tuning the input pipeline only pays off when the GPU is waiting for it.

---

## 🔍 Viewing a Profile

All screenshots are from real runs on a GeForce 940MX.

### Text summary

`make profile` finishes by printing where the time went: GPU busy time, memory copies, time per
training phase and the most expensive kernels.

![Text summary of a training profile](docs/images/profile-summary.png)

### Browser timeline

`make timeline` turns a saved profile into a zoomable page that opens offline in any browser. It writes
`profiles/pytorch_baseline.html`; use `REPORT=` to pick another profile.

![Timeline of 15 training steps](docs/images/timeline-overview.png)

The kernel row is solid, so the GPU is almost never idle. The CPU queues work ahead, then waits for the
GPU at the end (`final_sync`).

Zooming in shows individual kernels. Here, 60 ms around the boundary between two batches: the GPU pauses
briefly while the next batch is copied over.

![Timeline zoomed in to 60 ms](docs/images/timeline-step.png)

Inference, from `make profile-infer` followed by `make timeline REPORT=pytorch_infer`:

![Timeline of an inference run](docs/images/timeline-infer.png)

### Comparing settings

The `make sweep-*` commands profile each setting in turn and print a Markdown table:

![Batch size sweep results](docs/images/sweep-batch.png)

### Nsight Systems GUI

For the full detail, open the report in NVIDIA's own viewer:

```bash
nsys-ui profiles/pytorch_baseline.nsys-rep
```

The viewer can be a newer release than the `nsys` that recorded the profile. On Ubuntu 24.04 with a
940MX, the 2024.5.1 viewer crashed after startup, although recording worked. The 2026.5.2 viewer needs one
extra library to start: `sudo apt install libxcb-cursor0`. If the viewer doesn't work for you, use
`make timeline`.

---

## 💡 Key Lessons Learned

- **Data loading bottleneck:** On a fast GPU, too few DataLoader workers leave the GPU waiting for
  batches. Adding workers and setting `pin_memory=True` reduces that idle time.
- **Memory-bound vs. compute-bound:** Some kernels are limited by memory bandwidth rather than compute,
  so a busy GPU is not necessarily using its full compute capacity.
- **Sync points matter:** Unnecessary `.cpu()` calls or printing GPU tensors during training forces the
  CPU to wait for the GPU, which stops it from queuing work ahead.

---

## 📄 License

[GNU Affero General Public License v3.0](LICENSE)
