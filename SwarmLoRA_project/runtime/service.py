"""Single-node lifecycle for the original SwarmLoRA controller, aggregator and workers."""
import contextlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def await_terminal(origin, plan):
    deadline = origin["replay_t0_s"] + plan.entries[-1].offset_s + 1805
    with Path(origin["result_path"]).open() as journal:
        while time.monotonic() < deadline:
            start = journal.tell()
            line = journal.readline()
            if not line.endswith("\n"):
                journal.seek(start)
                time.sleep(.1)
                continue
            last = json.loads(line)
            if last["event"] in ("http_replay_complete", "http_replay_incomplete"):
                return last
    raise TimeoutError("Missing original HTTP replay terminal")


def loopback(port, path, data=None, timeout=2):
    url = f"http://127.0.0.1:{port}/{path}"
    body = None if data is None else json.dumps(data).encode()
    api = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with api.open(req, timeout=timeout) as response:
        return json.load(response)


@contextlib.contextmanager
def running(command, project, env, log, health_port):
    with log.open("xb") as handle:
        child = subprocess.Popen(command, cwd=project, env=env, stdout=handle, stderr=subprocess.STDOUT)
        try:
            start = time.monotonic()
            while child.poll() is None and time.monotonic() - start < 180:
                try:
                    status = loopback(health_port, "health")
                except OSError:
                    time.sleep(.1)
                    continue
                yield status
                return
            raise RuntimeError(f"See {log} for native startup or exit")
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=60)

@contextlib.contextmanager
def original(cfg, box, logs, helper, sign, lease_dir, group, record):
    src = Path(cfg["source_dir"])
    ctrl = cfg["controller_port"]
    runtime = Path(tempfile.mkdtemp(prefix="swarm-", dir=f"/run/user/{os.getuid()}"))
    py = cfg["swarm_python"]
    env = dict(os.environ)
    env.pop("USE_TORCH", None)
    env.update(PYTORCH_NVML_BASED_CUDA_CHECK="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", AGG_SECRET=secrets.token_urlsafe(32),
               SWARM_GPU_UUIDS=",".join(cfg["gpu_uuids"]), SWARM_SERVICE_PATH=str(group),
               SWARM_RUNTIME=str(runtime), SWARM_ARTIFACT_ROOT=sign["cache_dir"],
               SWARM_LOG_DIR=str(logs), SWARM_EVENT_LOG=str(logs / "worker_events.jsonl"),
               SWARM_MODEL=cfg["backbone"], SWARM_LEASE_DIR=str(lease_dir),
               SWARM_OBSERVER_PY=sys.executable,
               SWARM_CARD_OWNER=str(Path(__file__).with_name("own_card.py")),
               MAX_WORKERS_PER_GPU=str(cfg["workers_per_gpu"]), ADMISSION_SLO_S="6",
               PYTHONPATH=os.pathsep.join([str(src / "src"), str(src), str(helper.parent), cfg["main_repo"]]))
    n = len(cfg["gpu_uuids"])
    ports, health = cfg["registration_ports"], cfg["health_ports"]
    mapping = lambda seq: ",".join(f"{i}:{p}" for i, p in enumerate(seq))
    lead = [sys.executable, "-B", env["SWARM_CARD_OWNER"], "0", py, "src/aggregator.py",
            "--device", "cuda:0", "--port", str(ports[0]), "--health-port", str(health[0])]
    router = [py, "-m", "controller.controller", "--port", str(ctrl),
              "--aggregator-port-map", mapping(ports),
              "--aggregator-health-port-map", mapping(health),
              "--worker-devices", ",".join(f"cuda:{i}" for i in range(n)),
              "--base-port", str(cfg["worker_base_port"]), "--scheduler", "lorant", "--scale-down-delay", "40"]
    with running(lead, src, env, logs / "aggregator_0.log", health[0]) as base:
        record["initial_aggregator"] = base
        with running(router, src, env, logs / "controller.log", ctrl) as initial:
            record["controller"] = initial
            yield ctrl



def main(path):
    cfg = json.loads(path.read_text())
    box = path.parent
    helper = Path(cfg["helper"])
    sys.path[:0] = [cfg["main_repo"], str(helper.parent)]
    from scripts import ieee_tc_preflight as guard
    import prepare_ieee_tc_serverless_stack as stack
    import ieee_tc_serverless_measurement as support
    from faaslora.metrics.metrics_collector import PhysicalGPUDeployment

    owner = guard.verify_current_service()
    origin = json.loads(Path(os.environ["FAASLORA_TC_LAUNCH_RECEIPT"]).read_text())["external_replay"]
    if (origin["config_sha256"] != stack.sha(path.read_bytes())
            or Path(stack.__file__).resolve() != helper.resolve()):
        raise ValueError("Service and arrival configuration differ")
    stack.validate_http_lifecycle_contract(cfg)
    plan = stack.load_http_replay_plan(cfg)
    run = PhysicalGPUDeployment(root=box / "physical", plan=plan, context=origin)
    group = Path(owner["service_identity"]["path"])
    ctrl = cfg["controller_port"]
    logs = box / "server"
    logs.mkdir(mode=0o700)
    options = stack.pre_ready_ingress_options(cfg, ctrl, cfg["model"], logs)
    record = dict(deployment_notice_s=origin["deployment_notice_s"], source=cfg["source_revision"])
    with support.PreReadyHTTPIngress(**options) as ingress:
        try:
            sign, paths = stack.prepare_remote_artifacts(cfg, box, "/" + str(group.relative_to("/sys/fs/cgroup")))
            with original(cfg, box, logs, helper, sign, run.allocations, group, record) as port:
                # As in the paper driver, prewarm copies of one fixed ID only.
                # Arrivals keep their original timestamps throughout.
                warm = min(20, len(cfg["gpu_uuids"]) * cfg["workers_per_gpu"])
                record["prewarm"] = loopback(port, "prewarm",
                    {"adapters": {paths[cfg["prewarm_adapter"]]: warm}}, timeout=300)
                ingress.router_ready()
                record["ingress_ready_s"] = time.monotonic()
                record["replay"] = await_terminal(origin, plan)
        finally:
            record["stopped_s"] = time.monotonic()
            with (box / "native_status.json").open("x") as stream:
                json.dump(record, stream, indent=2)
            stack.record_http_physical_terminals(run, origin["result_path"])
            run.finalize()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
