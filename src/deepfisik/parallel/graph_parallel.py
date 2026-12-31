"""Single-node torchrun utilities shared by both graph workflows."""
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from deepfisik.parallel import gpu_guard
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader


def size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def primary():
    return rank() == 0


def barrier():
    if size() > 1:
        dist.barrier()


def log(*args, **kwargs):
    if primary():
        print(*args, **kwargs)


@contextmanager
def session(args):
    """Guard direct Python and torchrun invocations outside the Slurm supervisor."""
    with _session(args) as device:
        direct = device.type == "cuda" and not os.getenv("DEEPFISIK_ACTIVE_GPUS")
        if direct:
            gpu_guard.check_worker(device, "before")
        try:
            yield device
        except BaseException:
            if direct:
                try:
                    gpu_guard.check_worker(device, "after", success=False)
                except Exception as error:
                    print(f"Final GPU check: {error}", flush=True)
            raise
        else:
            if direct:
                gpu_guard.check_worker(device, "after", success=True)


@contextmanager
def _session(args):
    """Use one process per device. CPU/Gloo also exercises the distributed path."""
    requested = getattr(args, "device", "cpu")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested not in ("cuda", "cpu") and not (requested.startswith("cuda:") and requested[5:].isdigit()):
        raise ValueError("Use --device auto, cpu, cuda or cuda:INDEX")
    device = torch.device(requested)
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index or 0) >= torch.cuda.device_count()):
        raise ValueError("No matching CUDA device. Run deepfisik doctor or choose --device cpu.")
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world == 1:
        yield device
        return
    if args.command not in ("train", "finetune", "calibrate", "predict"):
        raise ValueError(f"Use one process for {args.command}")
    if int(os.environ["LOCAL_WORLD_SIZE"]) != world:
        raise ValueError("Use torchrun on one node")
    local = int(os.environ["LOCAL_RANK"])
    if device.type == "cuda":
        if device.index is not None or torch.cuda.device_count() < world:
            raise ValueError("Use --device cuda and allocate one visible GPU per process")
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Distributed training supports CPU and CUDA")
    timeout = timedelta(hours=1)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timeout)
    try:
        # Gather large NumPy embeddings on the host, never in the CUDA allocator.
        args.host_group = (dist.new_group(backend="gloo", timeout=timeout)
                           if device.type == "cuda" else dist.group.WORLD)
        log(f"{world} workers using {dist.get_backend()} for {args.command}", flush=True)
        yield device
    finally:
        dist.destroy_process_group()


def fresh(path, create):
    if primary():
        create(path)
    barrier()
    return Path(path)


def write(writer, path, value):
    if primary():
        writer(path, value)
    # Other ranks may immediately read the manifest for its checkpoint digest.
    barrier()


def wrap(net, device):
    if size() == 1:
        return net
    # The diagnostic edge reconstruction is returned but never enters either loss.
    # Exclude its parameters from gradient reduction and Adam weight decay.
    if hasattr(net, "edge_decode"):
        net.edge_decode.requires_grad_(False)
    device = torch.device(device)
    ids = [device.index] if device.type == "cuda" else None
    return DistributedDataParallel(net, device_ids=ids)


def bare(net):
    return net.module if isinstance(net, DistributedDataParallel) else net


class GraphBatches:
    """Shard shuffled global updates, keeping entire graphs on a single rank.

    Global batch B and accumulation A mean B*A examples per optimizer step,
    independent of worker count. Balance the last window across ranks as well.
    """
    def __init__(self, n, batch, accumulation, seed, workers, worker):
        self.n, self.seed, self.epoch = n, seed, 0
        self.steps = []
        width = batch * accumulation
        for start in range(0, n, width):
            actual = min(n - start, width)
            rounds = math.ceil(actual / (batch * workers))
            local = range(start + worker, start + actual, workers)
            for j in range(rounds):
                lo = len(local) * j // rounds
                hi = len(local) * (j + 1) // rounds
                indices = local[lo:hi]
                self.steps.append((indices, actual, j == 0, j + 1 == rounds))

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        order = torch.randperm(self.n, generator=generator).tolist()
        for indices, _, _, _ in self.steps:
            # If a tail is smaller than the world, idle ranks still participate
            # in DDP backward. Their stand-in has zero loss and metric weight.
            yield [order[i] for i in indices] or [order[0]]

    def __len__(self):
        return len(self.steps)


def loader(dataset, indices, args, shuffle=False):
    """Shard evaluation contiguously to restore original order by concatenation."""
    b, a = args.batch_size, getattr(args, "accumulation_steps", 1)
    if b < 1 or a < 1 or args.num_workers < 0:
        raise ValueError("Batch and accumulation must be positive, workers nonnegative")
    kw = dict(num_workers=args.num_workers, generator=torch.Generator().manual_seed(args.seed))
    if size() > 1:
        if args.num_workers:
            kw["multiprocessing_context"] = "spawn"
        if shuffle:
            plan = GraphBatches(len(indices), b, a, args.seed, size(), rank())
            return DataLoader(Subset(dataset, indices), batch_sampler=plan, **kw)
        # Preserve the exact single-process inference batches. Changing their
        # boundaries can perturb near-tied distances used for OOD calibration.
        n_batches = math.ceil(len(indices) / b)
        start = b * (n_batches * rank() // size())
        stop = b * (n_batches * (rank() + 1) // size())
        indices = indices[start:stop]
    return DataLoader(Subset(dataset, indices), batch_size=b, shuffle=shuffle, **kw)


def epoch(device, batches, net, objective, metrics, optimizer=None, accumulation=1):
    """objective returns batch means, with the differentiable loss first."""
    if accumulation < 1:
        raise ValueError("accumulation_steps must be positive")
    training = optimizer is not None
    net.train(training)
    if not training:
        # No per-forward collectives for validation: ranks can have unequal lengths.
        net = bare(net)
        if size() > 1:
            for buf in net.buffers():
                dist.broadcast(buf, src=0)
    totals = torch.zeros(metrics + 1, dtype=torch.float64, device=device)
    seen = updates = global_seen = 0
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(batches):
            count = batch.num_graphs
            if training:
                if size() > 1:
                    indices, window, first, last = batches.batch_sampler.steps[i]
                    count = len(indices)
                else:
                    first = i % accumulation == 0
                    last = (i + 1) % accumulation == 0 or i + 1 == len(batches)
                    if first:
                        window = min(accumulation * batches.batch_size, len(batches.dataset) - seen)
                if first:
                    optimizer.zero_grad(set_to_none=True)
            skip_sync = training and size() > 1 and not last
            with net.no_sync() if skip_sync else nullcontext():
                values = objective(net, batch)
                if not torch.isfinite(values[0]):
                    raise ValueError("Nonfinite training/validation loss")
                if training:
                    # DDP averages over workers. Normalize by actual global graphs.
                    (values[0] * (size() * count / window)).backward()
            totals[0] += count
            totals[1:] += torch.stack([v.detach().double() for v in values]) * count
            del values
            seen += count
            if training and last:
                optimizer.step()
                updates += 1
                global_seen += window
                if accumulation > 1 and primary() and (
                        updates == 1 or updates % 50 == 0 or i + 1 == len(batches)):
                    msg = f"Training graphs {global_seen}/{len(batches.dataset)}"
                    if torch.device(device).type == "cuda":
                        peak = torch.cuda.max_memory_allocated(device) / 2**30
                        msg += f", peak CUDA allocation {peak:.2f} GiB"
                    log(msg, flush=True)
    if size() > 1:
        dist.all_reduce(totals)
    if not totals[0]:
        raise ValueError("Empty training/validation loader")
    return (totals[1:] / totals[0]).tolist()


def extract(fn, model, batches, device, args, **kwargs):
    """Gather only on rank zero, including when there are fewer inputs than ranks."""
    if size() == 1:
        return fn(model, batches, device, **kwargs)
    local = fn(model, batches, device, **kwargs) if len(batches) else None
    parts = [None] * size() if primary() else None
    dist.gather_object(local, parts, dst=0, group=args.host_group)
    if primary():
        parts = [p for p in parts if p is not None]
        if not parts:
            raise ValueError("Empty dataset")
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def baselines(fn, batches, args):
    """Global train-only node and edge means, weighted by element counts."""
    if size() == 1:
        return fn(batches)
    sums = None
    for data in batches:
        item = (data.x.double().sum(0), data.edge_attr.double().sum(0),
                len(data.x), len(data.edge_attr))
        sums = item if sums is None else tuple(x + y for x, y in zip(sums, item))
    parts = [None] * size()
    dist.all_gather_object(parts, sums, group=args.host_group)
    ns, es, nn, ne = (sum(v) for v in zip(*(p for p in parts if p is not None)))
    if not nn or not ne:
        raise ValueError("Training data must include nodes and edges")
    return (ns / nn).float().tolist(), (es / ne).float().tolist()
