"""Memory sizing only. No timed requests, candidate search, or performance row."""
import json
import os
from pathlib import Path
import subprocess
import sys

from service import original, loopback


def free_mib(devices):
    text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"
    ], text=True)
    by_uuid = {u: int(m) for u, m in (line.split(",") for line in text.splitlines())}
    return [by_uuid[u] for u in devices]


def size(path):
    cfg = json.loads(path.read_text())
    box, helper = path.parent, Path(cfg["helper"])
    sys.path[:0] = [cfg["main_repo"], str(helper.parent)]
    from scripts import ieee_tc_preflight as guard
    import prepare_ieee_tc_serverless_stack as stack
    from faaslora.datasets.workload_generator import prepare_frozen_http_request
    from transformers import AutoTokenizer

    owner = guard.verify_current_service()
    group = Path(owner["service_identity"]["path"])
    launch = json.loads(Path(os.environ["FAASLORA_TC_LAUNCH_RECEIPT"]).read_text())
    if "external_replay" in launch or cfg["workers_per_gpu"] != 1:
        raise ValueError("Sizing is separate from workload replay")
    sign, paths = stack.prepare_remote_artifacts(cfg, box, "/" + str(group.relative_to("/sys/fs/cgroup")))
    logs = box / "server"
    lease_dir = box / "physical_allocations"
    logs.mkdir(mode=0o700)
    lease_dir.mkdir(mode=0o700)
    plan = stack.load_http_replay_plan(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"], local_files_only=True)
    chosen = cfg["prewarm_adapter"]
    sample = next(e for e in plan.entries if json.loads(e.source_json)["adapter_id"] == chosen)
    req = prepare_frozen_http_request(sample, tokenizer, cfg["model"])
    uuids = cfg["gpu_uuids"]
    observed = dict(source=cfg["source_revision"], adapter=chosen)
    observed["before_mib"] = before = free_mib(uuids)
    # Fill the first slot of the first card only. Account for MPS, the loaded
    # base and the first actual matrix operations before estimating capacity.
    single = dict(cfg, gpu_uuids=uuids[:1])
    with original(single, box, logs, helper, sign, lease_dir, group, observed) as port:
        observed["base_mib"] = base = free_mib(uuids)[0]
        warm = loopback(port, "prewarm", {"adapters": {paths[chosen]: 1}}, timeout=220)
        if warm["spawned"] != 1:
            raise RuntimeError(f"Worker initialization failed: {warm}")
        observed["resident_mib"] = free_mib(uuids)[0]
        probe = dict(request_id="capacity:" + req["request_id"], prompt=req["prompt"],
                     max_tokens=req["target_tokens"], adapter_id=paths[chosen], do_sample=False,
                     temperature=0.0, top_p=1.0)
        out = loopback(port, "inference", probe, timeout=300)
        if (out["native_adapter_id"] != paths[chosen] or out["native_prompt_token_ids"] != req["input_token_ids"]
                or len(out["native_output_ids"]) != req["target_tokens"]):
            raise RuntimeError("Native memory characterization did not run the requested operation")
        observed["after_compute_mib"] = used = free_mib(uuids)[0]
        observed["probe"] = dict(prompt_tokens=len(out["native_prompt_token_ids"]),
                                 generated_tokens=len(out["native_output_ids"]))
    observed["after_release_mib"] = free_mib(uuids)
    # Count full first-use growth as per-worker, even for lazily loaded shared
    # kernels. Keep space for a rank-16 adapter swap and the active KV block set.
    shared = before[0] - base
    per_process = base - min(used, observed["resident_mib"])
    arch = json.loads((Path(cfg["backbone"]) / "config.json").read_text())
    layers, hidden, heads = (arch[k] for k in ("num_hidden_layers", "hidden_size", "num_attention_heads"))
    kv_heads = arch.get("num_key_value_heads", heads)
    kv_width = kv_heads * (hidden // heads)
    kv_mib = 2 * layers * kv_width * 1024 * 2 // (1 << 20)
    # Fused rank-16 Q/K/V plus O for each layer, FP16. During a swap the
    # previous and new adapter may be live at the same time.
    # FusedLoRA stores three input factors and a block output with three
    # ranks over Q+K+V. Only Q (and both O factors) has full width on GQA.
    factor_width = 3 * hidden + 3 * (hidden + 2 * kv_width) + 2 * hidden
    swap_mib = (layers * 16 * factor_width * 2 + (1 << 20) - 1) // (1 << 20)
    if not (shared > 0 and per_process >= kv_mib):
        raise ValueError("Cannot infer per-worker headroom from device memory")
    cap = min(22, (min(before) - shared - kv_mib) // (per_process + swap_mib))
    summary = dict(upstream=cfg["source_revision"], model=cfg["study_model"], workers_per_gpu=cap, gpu_uuids=uuids,
                   service_mib=shared, slot_growth_mib=per_process, swap_mib=swap_mib, kv_mib=kv_mib,
                   available_mib=before, adapter=chosen, performance_observation=False)
    with (box / "capacity.json").open("x") as f:
        json.dump(dict(measurements=observed, configuration=summary), f, indent=2)


if __name__ == "__main__":
    size(Path(sys.argv[1]).resolve(strict=True))
