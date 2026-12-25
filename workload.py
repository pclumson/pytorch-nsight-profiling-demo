"""ResNet-18 training/inference workload, annotated with NVTX for Nsight Systems.

Warm-up steps run first. The measured steps are then bracketed by
torch.cuda.profiler.start()/stop(), so `nsys --capture-range=cudaProfilerApi`
records steady-state work only, not imports, CUDA init or cuDNN tuning.
"""

import argparse
import time
from contextlib import contextmanager

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class SyntheticImages(Dataset):
    """Random CIFAR-shaped images: same CPU transform cost, no download."""

    def __init__(self, transform, size=50_000):
        gen = torch.Generator().manual_seed(0)
        self.images = torch.randint(0, 256, (1024, 32, 32, 3), dtype=torch.uint8, generator=gen).numpy()
        self.labels = torch.randint(0, 10, (1024,), generator=gen).tolist()
        self.transform, self.size = transform, size
        self.to_pil = transforms.ToPILImage()

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        i %= len(self.images)
        return self.transform(self.to_pil(self.images[i])), self.labels[i]


def make_loader(args):
    augment = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    transform = transforms.Compose(
        (augment if args.mode == "train" else [])
        + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    if args.data == "cifar10":
        dataset = datasets.CIFAR10("data", train=args.mode == "train", download=True, transform=transform)
    else:
        dataset = SyntheticImages(transform)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.mode == "train",
        num_workers=args.workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )


def make_model():
    """ResNet-18 with the usual CIFAR stem (3x3 conv, no max-pool)."""
    model = models.resnet18(num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


@contextmanager
def nvtx(name):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def endless(loader):
    while True:
        yield from loader


def run(args):
    device = torch.device("cuda")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    model = make_model().to(device)
    training = args.mode == "train"
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    batches = endless(make_loader(args))

    def step():
        with nvtx("data_wait"):
            images, labels = next(batches)
        with nvtx("to_device"):
            images = images.to(device, non_blocking=args.pin_memory)
            labels = labels.to(device, non_blocking=args.pin_memory)
        if not training:
            with nvtx("forward"), torch.inference_mode():
                model(images)
            return
        with nvtx("forward"):
            loss = criterion(model(images), labels)
        with nvtx("backward"):
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        with nvtx("optimizer"):
            optimizer.step()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    start = time.perf_counter()
    with nvtx("measured"):
        for i in range(args.steps):
            with nvtx(f"step_{i}"):
                step()
        with nvtx("final_sync"):
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    torch.cuda.profiler.stop()

    print(
        f"{args.mode}: batch={args.batch_size} workers={args.workers} pin_memory={args.pin_memory} | "
        f"{args.steps * args.batch_size / elapsed:.1f} images/s, "
        f"{1000 * elapsed / args.steps:.1f} ms/step, "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["train", "infer"], default="train")
    p.add_argument("--data", choices=["synthetic", "cifar10"], default="synthetic")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--warmup", type=int, default=5, help="unprofiled steps to run first")
    p.add_argument("--steps", type=int, default=30, help="profiled steps")
    args = p.parse_args()
    if args.steps < 1 or args.warmup < 0 or args.batch_size < 1 or args.workers < 0:
        p.error("--steps and --batch-size must be >= 1; --warmup and --workers must be >= 0")
    return args


if __name__ == "__main__":
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No usable CUDA GPU found (check nvidia-smi and your PyTorch build).")
    run(args)
