"""Validate native SwarmLoRA results against the same prepared workload."""
import hashlib
import json
import math
from pathlib import Path


def verified(prepared, response, event, completed, clock_id):
    native = response["metrics"]["ieee_tc"]
    ingress = native["ingress"]
    adapter = native["native_adapter_path"]
    aid = prepared["adapter_id"]
    rid = prepared["request_id"]
    n = prepared["target_tokens"]
    ids, times = native["native_output_ids"], native["native_times_s"]
    if (not native["success"] or response["id"] != rid or native["native_request_id"] != rid
            or not Path(adapter).is_absolute() or Path(adapter).name != aid
            or native["routed_adapter"] != adapter or native["native_adapter_id"] != adapter
            or native["native_worker_pid"] != native["routed_to_pid"]
            or native["timing_contract"] != "ieee_tc_swarm_native_v1"):
        raise ValueError("Native routing or request identity differs")
    if (prepared["input_token_ids"] != native["native_prompt_token_ids"]
            or prepared["canonical_prompt_sha256"] != native["prompt_sha256"]
            or len(ids) != n or len(times) != n or response["usage"]["completion_tokens"] != n
            or native["native_output_tokens"] != n
            or not all(type(i) is int and i >= 0 for i in ids)
            or native["completion_token_ids_sha256"] != hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()).hexdigest()):
        raise ValueError("Prompt identity or native generation length differs")
    record = native["load_record"]
    if (record["tc_artifact_id"] != aid
            or record["tc_artifact_manifest_sha256"] != prepared["artifact_manifest_sha256"]
            or record["tc_artifact_content_sha256"] != prepared["artifact_content_sha256"]
            or record["tc_artifact_delivery_mode"] != "prepublished_gzip_v1"
            or record["tc_artifact_resolve_completed_s"] > times[0]):
        raise ValueError("Current adapter does not reference a verified run-owned load")
    stages = [event["planned_arrival_s"], event["client_submit_s"],
              ingress["tc_ingress_received_s"], ingress["tc_ingress_forwarded_s"],
              native["controller_arrived_s"], *times, completed]
    if (ingress["tc_clock_id"] != clock_id or not all(map(math.isfinite, stages))
            or any(b < a for a, b in zip(stages, stages[1:]))
            or times[0] != native["native_first_token_monotonic_s"]
            or times[-1] != native["native_last_token_monotonic_s"]):
        raise ValueError("Native output events and delivery clock are not ordered")
    return dict(protocol_valid=True, native_output_tokens=n,
                adapter_id=aid, request_id=rid, instance_id=native["routed_to_worker"],
                ttft_ms=(times[0] - stages[0]) * 1000,
                tpot_ms=(times[-1] - times[0]) * 1000 / (n - 1) if n > 1 else None,
                e2e_ms=(times[-1] - stages[0]) * 1000,
                native_first_token_monotonic_s=times[0],
                native_last_token_monotonic_s=times[-1],
                load_reference=record["tc_artifact_request_id"])
