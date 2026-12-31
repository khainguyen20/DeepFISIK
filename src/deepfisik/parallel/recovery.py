"""Atomic epoch checkpoints for single-node DeepFISIK training."""
import fcntl
import json
import os
from pathlib import Path
import random
import tempfile
import time
import uuid
import weakref

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from deepfisik.parallel import gpu_guard
from deepfisik.parallel import graph_parallel as parallel


def atomic(path, writer):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                     delete=False) as stream:
        tmp = Path(stream.name)
    try:
        writer(tmp)
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    text = json.dumps(value, indent=2) + "\n"
    atomic(path, lambda tmp: tmp.write_text(text))


def save(path, value):
    atomic(path, lambda tmp: torch.save(value, tmp))


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class Run:
    """Validate identity and manifests before any resume writes."""
    def __init__(self, args, create, manifest):
        self.folder = Path(args.out)
        self.resume = args.resume
        self.host_group = getattr(args, "host_group", None)
        config = {k: v for k, v in vars(args).items()
                  if k not in ("resume", "out", "device", "num_workers", "host_group", "cache_dir")}
        config = json.loads(json.dumps(config, default=str))
        marker = self.folder / "recovery.json"
        splits = self.folder / "splits.json"
        if parallel.primary():
            if not self.resume:
                create(self.folder)
            elif not marker.is_file() or (self.folder / "run_complete.json").exists():
                raise ValueError("Use --resume only for an interrupted run with recovery.json")
            self.lock = (self.folder / ".training.lock").open("a")
            self.release = weakref.finalize(self, self.lock.close)
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another training process owns this run folder") from exc
            if self.resume:
                info = json.loads(marker.read_text())
                if info["version"] != 1 or info["options"] != config:
                    raise ValueError("Resume requires the original training command and settings")
                if json.loads(splits.read_text()) != manifest:
                    raise ValueError("Resume requires unchanged graphs and split membership")
                if not (self.folder / "latest_checkpoint.pt").is_file() and any(
                        (self.folder / name).exists() for name in
                        ("training_history.csv", "best_checkpoint.pt")):
                    raise ValueError("Missing latest_checkpoint.pt for this interrupted run")
            else:
                if marker.exists():
                    raise ValueError("Existing run requires --resume")
                write_json(splits, manifest)
                write_json(marker, dict(version=1, run_id=uuid.uuid4().hex,
                                        launch_id=os.getenv("DEEPFISIK_LAUNCH_ID"), options=config))
        parallel.barrier()
        self.run_id = json.loads(marker.read_text())["run_id"]
        self.latest = self.folder / "latest_checkpoint.pt"
        self.state = read(self.latest) if self.resume and self.latest.exists() else None
        if self.state and self.state["run_id"] != self.run_id:
            raise ValueError("Checkpoint belongs to another run")

    def record(self, name, value):
        path = self.folder / name
        if parallel.primary():
            if self.resume and path.exists():
                saved = json.loads(path.read_text())
                current = json.loads(json.dumps(value))
                # Allow changed device topology, preserving the original settings on disk.
                for key in ("device", "world_size"):
                    saved.pop(key, None)
                    current.pop(key, None)
                if saved != current:
                    raise ValueError(f"Cannot resume with changed {name}")
            else:
                write_json(path, value)
        parallel.barrier()

    def complete(self):
        # Called after the selected model's calibration and test outputs are written.
        if parallel.primary():
            write_json(self.folder / "run_complete.json",
                       dict(run_id=self.run_id, world_size=parallel.size(), completed=time.time()))
            self.release()
        parallel.barrier()


def rng_state(device, loaders):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                loaders=[loader.generator.get_state() if getattr(loader, "generator", None)
                         is not None else None for loader in loaders])


def restore_rng(state, device, loaders, epoch):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    for loader, saved in zip(loaders, state["loaders"]):
        if saved is not None:
            loader.generator.set_state(saved)
        sampler = getattr(loader, "batch_sampler", None)
        if isinstance(sampler, parallel.GraphBatches):
            sampler.epoch = epoch


class EpochState:
    """The latest snapshot is authoritative for history and best weights on recovery."""
    def __init__(self, run, folder, model, optimizer, scheduler, device, loaders, metadata):
        self.run, self.folder = run, Path(folder)
        self.model, self.optimizer, self.scheduler = parallel.bare(model), optimizer, scheduler
        self.device, self.loaders = torch.device(device), loaders
        self.rows, self.stale = [], 0
        self.best = self.threshold = float("inf")
        self.selected = None
        self.started = time.monotonic()
        self.resume = run is not None and run.state is not None
        if self.resume:
            state = run.state
            if state["splits_sha256"] != metadata["splits_sha256"]:
                raise ValueError("Saved split digest differs from the checkpoint")
            self.model.load_state_dict(state["model_state_dict"], strict=True)
            optimizer.load_state_dict(state["optimizer_state_dict"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler_state_dict"])
            self.rows, self.stale = state["history"], state["stale"]
            self.best, self.threshold = state["best"], state["best_for_stopping"]
            self.selected = state["best_checkpoint"] if parallel.primary() else None
            if len(self.rows) != state["epoch"] + 1:
                raise ValueError("Recovery checkpoint history is inconsistent")
            self.started -= state["elapsed_minutes"] * 60
            states = state["rng_states"]
            restore_rng(states[parallel.rank() % len(states)], self.device, loaders, len(self.rows))
            run.state = None
            self.publish(True)
            parallel.barrier()
            parallel.log(f"Recovered {len(self.rows)} completed epochs, {len(states)} -> "
                         f"{parallel.size()} workers, stale={self.stale}", flush=True)
        self.metadata = metadata or {}

    def elapsed(self):
        return (time.monotonic() - self.started) / 60

    def publish(self, improved):
        if parallel.primary():
            if improved and self.selected is not None:
                save(self.folder / "best_checkpoint.pt", self.selected)
            if self.rows:
                atomic(self.folder / "training_history.csv",
                       lambda tmp: pd.DataFrame(self.rows).to_csv(tmp, index=False))

    def commit(self, selected=None):
        epoch = len(self.rows) - 1
        if self.run is not None:
            gpu_guard.check_worker(self.device, "epoch" if epoch >= 0 else "initialized",
                                   completed_epochs=epoch + 1)
            local = rng_state(self.device, self.loaders)
            states = [local]
            if parallel.size() > 1:
                states = [None] * parallel.size()
                dist.all_gather_object(states, local, group=self.run.host_group)
        if parallel.primary():
            if selected is not None:
                # Freeze an independent CPU copy so later optimizer steps cannot mutate it.
                self.selected = dict(selected, model_state_dict={
                    k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()})
            if self.run is not None:
                save(self.run.latest, dict(
                    version=1, run_id=self.run.run_id, epoch=epoch, history=self.rows,
                    model_state_dict=self.model.state_dict(),
                    optimizer_state_dict=self.optimizer.state_dict(),
                    scheduler_state_dict=self.scheduler.state_dict() if self.scheduler else None,
                    best_checkpoint=self.selected, best=self.best, best_for_stopping=self.threshold,
                    stale=self.stale, elapsed_minutes=self.elapsed(), rng_states=states,
                    splits_sha256=self.metadata["splits_sha256"],
                    metadata=self.metadata, world_size=parallel.size()))
            self.publish(selected is not None)
        parallel.barrier()
