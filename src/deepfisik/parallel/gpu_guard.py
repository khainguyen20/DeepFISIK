"""Health checks and bounded single-node restarts for the DeepFISIK launchers."""
import concurrent.futures
import ctypes
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import uuid


def visible_devices():
    """Map CUDA ordinals to physical UUIDs inside the current allocation/mask."""
    driver = ctypes.CDLL("libcuda.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"CUDA device discovery failed with status {code}")

    check(driver.cuInit(0))
    count = ctypes.c_int()
    check(driver.cuDeviceGetCount(ctypes.byref(count)))
    result = []
    for index in range(count.value):
        dev, raw = ctypes.c_int(), ctypes.create_string_buffer(16)
        check(driver.cuDeviceGet(ctypes.byref(dev), index))
        check(driver.cuDeviceGetUuid(ctypes.byref(raw), dev))
        result.append("GPU-" + str(uuid.UUID(bytes=raw.raw)))
    return result


def check_gpu(gpu):
    """Only current uncorrected errors or pending remaps exclude a card."""
    fields = "ecc.errors.uncorrected.volatile.total,remapped_rows.pending"
    result = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=" + fields,
                             "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "nvidia-smi failed")
    ecc, pending = [v.strip().lower().strip("[]") for v in result.stdout.strip().split(",")]
    unknown = {"n/a", "not supported"}
    if not ecc.isdigit() and ecc not in unknown:
        raise ValueError(f"Unexpected ECC status {ecc!r}")
    if pending not in unknown | {"yes", "no", "0", "1"}:
        raise ValueError(f"Unexpected remap status {pending!r}")
    return dict(volatile_uncorrected=ecc, remap_pending=pending,
                healthy=(ecc in unknown or int(ecc) == 0) and pending not in ("yes", "1"))


def probe(gpu):
    # A separate CUDA context keeps a failed kernel out of the launcher process.
    result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--probe"],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                            text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-600:] or "CUDA probe failed")


def inspect(gpu, compute=False):
    try:
        state = check_gpu(gpu)
        if compute and state["healthy"]:
            probe(gpu)
            state["compute"] = "passed"
        return dict(uuid=gpu, **state)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        return dict(uuid=gpu, healthy=False, error=str(error))


def event(phase, **fields):
    message = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   host=socket.gethostname(), job=os.getenv("SLURM_JOB_ID"),
                   phase=phase, **fields)
    line = json.dumps(message)
    print("GPU health " + line, flush=True)
    path = os.getenv("DEEPFISIK_HEALTH_LOG")
    if path:
        with open(path, "a") as stream:
            stream.write(line + "\n")


def scan(devices, phase, compute=False, **fields):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        states = list(pool.map(lambda gpu: inspect(gpu, compute), devices))
    event(phase, devices=states, **fields)
    return [item["uuid"] for item in states if item["healthy"]]


def check_worker(device, phase, **fields):
    """Direct CLI checks and per-epoch checks in the training processes."""
    if device.type != "cuda":
        return
    # The optional cluster supervisor sets DEEPFISIK_ACTIVE_GPUS. A standard
    # PyTorch install can run on CUDA without a separate nvidia-smi executable.
    if not os.getenv("DEEPFISIK_ACTIVE_GPUS") and os.getenv("DEEPFISIK_GPU_HEALTH") != "1":
        return
    index = device.index or 0
    allocated = os.getenv("DEEPFISIK_ACTIVE_GPUS")
    if allocated:
        if index != 0:
            return  # Rank zero queries all worker UUIDs once.
        devices = allocated.split(",")
    else:
        devices = [visible_devices()[index]]
    ok = scan(devices, phase, **fields)
    if ok != devices:
        raise RuntimeError("GPU health check failed. See the device report above.")


def command(script_args, count):
    cmd = [sys.executable, "-Bu"]
    if count > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc_per_node={count}"]
    return cmd + script_args


def output_dir(args):
    path = None
    for i, value in enumerate(args):
        if value == "--out" and i + 1 < len(args):
            path = args[i + 1]
        elif value.startswith("--out="):
            path = value.split("=", 1)[1]
    if not path:
        raise ValueError("Expected --out")
    return Path(path).resolve()


def supervise(count, args):
    folder = output_dir(args)
    # CUDA itself resolves relative indexes, Slurm masks, UUID masks and device order.
    visible = visible_devices()
    if not visible or not 1 <= count <= 4:
        raise RuntimeError("No allocated CUDA devices or invalid GPU count")
    if os.getenv("SLURM_JOB_ID") and not os.getenv("CUDA_VISIBLE_DEVICES"):
        allocated = int(os.getenv("SLURM_GPUS_ON_NODE") or count)
        if len(visible) > allocated:
            raise RuntimeError("Cannot identify allocated GPUs without a CUDA visibility mask")
    requested = visible[:count]
    if len(set(requested)) != len(requested):
        raise RuntimeError("Expected distinct physical GPUs")
    # Never adopt an existing run without an explicit resume.
    resume = "--resume" in args
    if not resume and folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Choose an empty --out or explicitly --resume: {folder}")
    if resume and not (folder / "recovery.json").is_file():
        raise ValueError(f"No resumable training run in {folder}")
    if resume and (folder / "run_complete.json").exists():
        raise ValueError("This run has already completed")
    token = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="deepfisik-health-") as tmp:
        health = Path(tmp) / "events.jsonl"
        os.environ["DEEPFISIK_HEALTH_LOG"] = str(health)
        try:
            active = scan(requested, "before", compute=True, requested=count)
            if not active:
                raise RuntimeError("No healthy GPUs left in the allocation")
            while True:
                mask = ",".join(active)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=mask, DEEPFISIK_ACTIVE_GPUS=mask,
                           DEEPFISIK_LAUNCH_ID=token)
                event("launch", workers=len(active), resume="--resume" in args, mask=mask)
                status = None
                try:
                    status = subprocess.call(command(args, len(active)), env=env)
                finally:
                    # Re-test compute after failures as the driver can still enumerate a bad card.
                    ok = scan(active, "after", compute=bool(status), exit_code=status)
                if status == 0:
                    if len(ok) != len(active):
                        event("warning", reason="Completed job failed the final GPU check")
                        return 1
                    return 0
                if status < 0 or status in (130, 137, 143) or not ok or ok == active:
                    return status if status > 0 else 128 - status
                # Every restart strictly decreases the GPU count. No CPU fallback.
                if (folder / "run_complete.json").exists():
                    return status
                if (folder / "recovery.json").exists():
                    if not resume:
                        info = json.loads((folder / "recovery.json").read_text())
                        if info["launch_id"] != token:
                            return status
                    if "--resume" not in args:
                        args = [*args, "--resume"]
                elif folder.exists() and any(folder.iterdir()):
                    return status
                event("retry", removed=sorted(set(active) - set(ok)), remaining=ok)
                active = ok
        finally:
            # Keep the initial folder empty until the training script has claimed it.
            os.environ.pop("DEEPFISIK_HEALTH_LOG", None)
            info = folder / "recovery.json"
            if info.is_file() and health.is_file():
                if resume or json.loads(info.read_text())["launch_id"] == token:
                    with (folder / "gpu_health.jsonl").open("a") as log:
                        log.write(health.read_text())


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        import torch
        x = torch.ones((1024, 1024), device="cuda")
        if not torch.all(x @ x == 1024).item():
            raise RuntimeError("CUDA matrix verification failed")
        torch.cuda.synchronize()
    else:
        sys.exit(supervise(int(sys.argv[1]), sys.argv[2:]))
