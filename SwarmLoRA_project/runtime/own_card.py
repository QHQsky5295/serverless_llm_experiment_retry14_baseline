"""One measured physical lease per SwarmLoRA aggregator, including its MPS clients."""
import asyncio
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from faaslora.metrics.metrics_collector import PhysicalGPUAllocation
from scripts import ieee_tc_preflight as guard


def own_card(index, argv):
    root = Path(os.environ["SWARM_RUNTIME"])
    pipe = root / f"mps_{index}"
    log = Path(os.environ["SWARM_LOG_DIR"]) / f"mps_{index}"
    for directory in (pipe, log):
        directory.mkdir(mode=0o700)
    service = Path(os.environ["SWARM_SERVICE_PATH"])
    nvml = guard.load_nvml_binding(Path(os.environ["FAASLORA_TC_NVML_BINDING"]),
                                    os.environ["FAASLORA_TC_NVML_SHA256"])
    lease = PhysicalGPUAllocation(root=Path(os.environ["SWARM_LEASE_DIR"]),
        census=guard.NativeGPUCensus(nvml), service_path=service, device_indices=[index],
        owner_identity=guard.gpu_process_identity(os.getpid()))
    uid, = lease.gpu_uuids
    if uid != os.environ["SWARM_GPU_UUIDS"].split(",")[index]:
        raise RuntimeError("Device index does not match current physical allocation")
    mps = dict(os.environ, CUDA_VISIBLE_DEVICES=uid,
               CUDA_MPS_PIPE_DIRECTORY=str(pipe), CUDA_MPS_LOG_DIRECTORY=str(log))
    ctl = ["nvidia-cuda-mps-control"]
    # Private pipe directory, same uid. Never target a system-wide daemon.
    subprocess.run([*ctl, "-d"], env=mps, check=True, timeout=10)
    child = None
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        if stopping:
            return 1
        child = subprocess.Popen(argv, env=mps)
        lease.bind_process(child, guard.gpu_process_identity(child.pid))
        while child.poll() is None and not stopping:
            sample = lease.census.sample(service)
            contexts = [dict(device_uuid=uid, pid=p["pid"], worker_rank=index)
                        for device in sample["devices"] if device["gpu_uuid"] == uid
                        for p in device["processes"] if p["kind"] == "compute" and p["service_member"]]
            if contexts:
                lease.confirm_workers(contexts)
                break
            time.sleep(0.1)
        if stopping and child.poll() is None:
            child.terminate()
        rc = child.wait()
        return 0 if stopping and rc in (0, -signal.SIGTERM) else rc
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
        subprocess.run(ctl, input="quit\n", text=True, check=True, env=mps, timeout=10)
        if any(e["event"] == "native_workers" for e in lease.events):
            asyncio.run(lease.wait_workers(timeout_s=30))
        lease.release()


if __name__ == "__main__":
    raise SystemExit(own_card(int(sys.argv[1]), sys.argv[2:]))
