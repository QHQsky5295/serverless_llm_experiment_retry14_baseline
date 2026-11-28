"""Derive an exclusive experimental TP1 GQA view from the corrected *measured* S-LoRA tree.

No build, model/weight copy, driver query or write to the input. The new extension must be
built and qualified separately at an idle boundary; an absent extension is an import error.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ieee_tc_slora_gqa_pages import Layout

HERE = Path(__file__).resolve().parent
CUDA = "slora/csrc/bgmv/"
IMPL, VEC, CFG, ALL = [CUDA+k for k in ("bgmv_impl.cuh", "vec_dtypes.cuh", "bgmv_config.h", "bgmv_all.cu")]
OPS = "slora/csrc/lora_ops.cc"
WEIGHTS = "slora/models/peft/layer_weights/lora_layer_weight.py"
ENGINE = "slora/models/peft/lora_unordered_batch_infer.py"
INFER = "slora/server/router/model_infer/infer_adapter.py"
RPC = "slora/server/router/model_infer/model_rpc.py"
ROUTER, QUEUE = ["slora/server/router/"+k for k in ("manager.py", "req_queue.py")]
ROTARY = "slora/models/llama/model.py"
PINS = {
    IMPL: "9e4145443059bfd15f0f205ec23d99f927c45518e27e79100cfe235263f9727c",
    VEC: "e67f19ca18447bcc3b6cfc90da015516dbb7d43d64eb9896d1cab8e09687318b",
    CFG: "05a138b36d0844811b82459fc1aa78a90787a6f0878a14df663bfbe847d13c70",
    ALL: "9e838a4fc5d3869f96c8cccc29c5d6d41d36873295b699056a04965d5c61e8f6",
    OPS: "852e29daee757524153455e32dfe791a100360fbc72ec4b49641825d490f18ce",
    WEIGHTS: "71fff39f6bfba68984acedb581b5b16af142f07247901d4c6fb896cfa2f55ec7",
    ENGINE: "97c51adc2687db4d0edc6adca26218372cfdde8e47a978918e355b6a4172c9a2",
    INFER: "dc3fa719a407bcaf85215c814bc569430455696fed1c4141c9b66db5fb3ea842",
    ROUTER: "6c700d0fe71a1df4ea9d6dba100749cc9dbb1ff5c4b4c7bec3cdf9d47d7c3de7",
    QUEUE: "50b156bdad1df12be8e7ab19ff8e90bc7b8bdb723c4e75073691f7c3c06c564d",
    RPC: "bf1c8094064509d96335c99869e2dbfe5ab42dd2b2ae17691c0534ba6c212a26",
    ROTARY: "6f73e1cfcdc6d60b12338cceed5ce6ead4b07111bb7c6d269069171e5e470197",
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def replace(s, old, new, n=1):
    if s.count(old) != n:
        raise ValueError("not the reviewed native source fragment: "+old[:75])
    return s.replace(old, new)


def method_body(s, name, replacement):
    f, = [t for t in ast.walk(ast.parse(s)) if isinstance(t, ast.FunctionDef) and t.name == name]
    lines = s.splitlines(keepends=True)
    # These measured methods have one-line signatures.
    return "".join(lines[:f.lineno]) + replacement + "\n" + "".join(lines[f.end_lineno:])


def native_kernel(s, geo):
    k = s[IMPL]
    k = replace(k, "#include <cuda/pipeline>", "#include <cuda/pipeline>\n#include <c10/cuda/CUDAStream.h>")
    k = replace(k, "namespace cg = cooperative_groups;", f"""namespace cg = cooperative_groups;
namespace tc_gqa {{
constexpr size_t page = {geo.page}, segments = {geo.hidden // geo.page};
template <typename T> __device__ __forceinline__ const T* page_address(
    const T* pool, const int64_t* ids, size_t start, size_t flat) {{
  return pool + size_t(ids[start + flat / page]) * page + flat % page;
}}
}} // namespace tc_gqa""")
    k = replace(k, "lora_ranks[lora_idx] / 4", "lora_ranks[lora_idx] / (4 * tc_gqa::segments)", 2)
    k = replace(k, "lora_rank * qkvo;\n  size_t idx = loc_indicies[mem_pos+j];",
                "lora_rank * tc_gqa::segments * qkvo;\n"
                "  size_t col = (threadIdx.y * tx + threadIdx.x) * vec_size;")
    k = replace(k, "W + idx * feat_in +\n                         (threadIdx.y * tx + threadIdx.x) * vec_size,",
                "tc_gqa::page_address(W, loc_indicies, mem_pos, j * feat_in + col),")
    k = replace(k, "W + idx * feat_in +\n                             tile_idx * tile_size +\n"
                "                             (threadIdx.y * tx + threadIdx.x) * vec_size,",
                "tc_gqa::page_address(W, loc_indicies, mem_pos, j * feat_in + tile_idx * tile_size + col),")
    # Only lane zero contains the whole warp reduction. A shared store by every lane
    # to the same partial is a race, particularly visible with signed, nonzero weights.
    k = replace(k, "y_warpwise[threadIdx.y] =", "if (threadIdx.x == 0) y_warpwise[threadIdx.y] =", 2)
    first, last = k.index("  size_t start_idx ="), k.index("  T scale =")
    k = k[:first] + """  size_t base = start_indicies[lora_idx] + qkvo * lora_rank * tc_gqa::segments;
  size_t flat = ((tile_idx * tz + threadIdx.z) * ty + threadIdx.y) * lora_rank +
                threadIdx.x * vec_size;
""" + k[last:]
    # Padded lanes of a short rank in a mixed batch must not even read a page ID.
    k = replace(k, "w_vec.load(W + (w_outer_idx * feat_out) + bin_offset);",
                "w_vec.load(tc_gqa::page_address(W, loc_indicies, base, flat));")
    k = replace(k, "<<<nblks, nthrs>>>", "<<<nblks, nthrs, 0, c10::cuda::getCurrentCUDAStream()>>>", 2)
    cfg = s[CFG].partition("// clang-format off")[0]
    cfg += "#define FOR_BGMV_WIDE_NARROW(f,T) " + " ".join(
        f"f(T,{r},{wide})" for r in (8, 16) for wide in (geo.page, geo.hidden)) + "\n"
    ops = replace(s[OPS], "  CHECK_INPUT(y);", """  CHECK_INPUT(lora_scales);
  TORCH_CHECK(qkvo >= 0 && qkvo < 4 && w.dim() == 3 && w.size(1)*w.size(2) == PAGE_WIDTH,
              "wrong model page geometry or projection");
  TORCH_CHECK(x.scalar_type() == at::ScalarType::Half && y.scalar_type() == x.scalar_type() &&
              w.scalar_type() == x.scalar_type() && lora_scales.scalar_type() == x.scalar_type(),
              "qualified GQA matrices and scales must all be FP16");
  for (const auto& t : {x, w, start_indicies, lora_ranks, loc_indicies, indicies, lora_scales})
    TORCH_CHECK(t.device() == y.device(), "mixed devices in S-LoRA GQA batch");
  TORCH_CHECK(start_indicies.dim()==1 && start_indicies.numel()>0 && loc_indicies.dim()==1 &&
              start_indicies.sizes()==lora_ranks.sizes() && start_indicies.sizes()==lora_scales.sizes(),
              "invalid native GQA residency metadata");
  CHECK_INPUT(y);""".replace("PAGE_WIDTH", str(geo.page)))
    return {IMPL: k, CFG: cfg, OPS: ops}


def sources(root, geo):
    s = {key:(root/key).read_bytes() for key in PINS}
    for key, val in s.items():
        if digest(val) != PINS[key]:
            raise ValueError("source does not match the reviewed measured revision: "+key)
    orig = {key:val.decode() for key,val in s.items()}
    out = native_kernel(orig, geo)
    out[WEIGHTS] = "from slora.tc_gqa_pages import pack_layer\n" + method_body(
        orig[WEIGHTS], "load_hf_weights_cpu", "        pack_layer(self, weights)")
    out[ENGINE] = replace(orig[ENGINE], "from slora._kernels import dispatch_bgmv",
                         "from slora._gqa_paged_bgmv import dispatch_bgmv")
    a = "from slora.tc_gqa_pages import copy_side\n" + orig[INFER]
    for side, member in enumerate(("key_buffer", "value_buffer")):
        a = method_body(a, "load_lora_" + "AB"[side],
                        f"        copy_side(self.mem_manager.{member}, adapter, loc, {side})")
    # Replace only executable attribute multiplications, not commented examples.
    import re
    pattern = r"\b((?:new_)?adapter)\.r \* 4\b"
    a = "".join(re.sub(pattern, r"\1.tc_paired_slots", line) if not line.lstrip().startswith("#") else line
                for line in a.splitlines(keepends=True))
    out[INFER] = a
    native_adapter = "slora/models/peft/lora_adapter.py"
    adapter = (root/native_adapter).read_text()
    if digest(adapter.encode()) != "3a603145d3198d3fc60ec3f7d433af1600764801ee9289b3cbdaccb56ecb2e45":
        raise ValueError("unreviewed native adapter model")
    out[native_adapter] = "from slora.tc_gqa_pages import Layout\n" + replace(adapter, '        self.r = self.lora_config["r"]',
        '        self.r = self.lora_config["r"]\n'
        '        self.tc_paired_slots = Layout.from_config(network_config, world_size).slots(self.r)')
    out[QUEUE] = replace(orig[QUEUE], "lora_ranks[req.adapter_dir] * 4",
                         "lora_ranks[req.adapter_dir] * self.tc_slots_per_rank", 2)
    head = ("from slora.tc_gqa_pages import Layout, require_native_mode\n"
            "from slora.utils.model_utils import get_model_config\n")
    out[ROUTER] = head + replace(orig[ROUTER], "        self.req_queue = get_scheduler(input_params, adapter_dirs)",
        "        require_native_mode(input_params, world_size)\n"
        "        self.req_queue = get_scheduler(input_params, adapter_dirs)\n"
        "        layout = Layout.from_config(get_model_config(weightdir, dummy=False), world_size)\n"
        f"        if (layout.hidden, layout.page) != ({geo.hidden}, {geo.page}):\n"
        "            raise ValueError('runtime model differs from native extension geometry')\n"
        "        self.req_queue.tc_slots_per_rank = layout.slots_per_rank")
    out[RPC] = "from slora.tc_gqa_pages import require_native_mode\n" + replace(orig[RPC],
        '        model_cfg = get_model_config(weight_dir, dummy=input_params.dummy)',
        '        require_native_mode(input_params, world_size)\n'
        '        model_cfg = get_model_config(weight_dir, dummy=input_params.dummy)')
    out["slora/tc_gqa_pages.py"] = (HERE/"ieee_tc_slora_gqa_pages.py").read_text()
    return out


def prepare(root, dest, config):
    root, dest, config = root.resolve(strict=True), dest.absolute(), config.resolve(strict=True)
    if dest.exists() or dest.is_symlink() or root in dest.resolve().parents:
        raise FileExistsError("must use a fresh destination outside the measured tree")
    prior = json.loads((root/"measurement_manifest.json").read_bytes())
    if (prior.get("model_compatibility") != "slora_llama3_frequency_map_v1"
            or prior.get("input_mode") != "canonical_token_ids_v1" or not prior.get("worker_lifecycle")
            or prior["model_config_sha256"] != digest(config.read_bytes())):
        raise ValueError("requires the corrected clock-observed same-input Llama3 view")
    geo = Layout.from_config(json.loads(config.read_bytes()))
    if geo.page % 1024 or geo.hidden % 1024:
        raise ValueError("the original native shrink/expand tiles must exactly divide both widths")
    changed = sources(root, geo)
    for name, content in changed.items():
        if name.endswith(".py"):
            ast.parse(content, filename=name)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/"view"
        out.mkdir()
        for parent, dirs, files in os.walk(root/"slora"):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            rel = Path(parent).relative_to(root)
            (out/rel).mkdir(parents=True, exist_ok=True)
            for filename in files:
                key = str(rel/filename)
                if key not in changed and not filename.endswith(".pyc"):
                    (out/key).symlink_to(root/key)
        for name, content in changed.items():
            (out/name).write_text(content)
        (out/"faaslora").symlink_to((root/"faaslora").resolve(strict=True),target_is_directory=True)
        prior.update(source_view=str(dest), host_layout="tp1_gqa_paired_pages_v1",
            parent_measured_manifest_sha256=digest((root/"measurement_manifest.json").read_bytes()),
            parent_corrected_view=str(root), gqa_sources_sha256=PINS,
            gqa_geometry=dict(hidden=geo.hidden, page=geo.page, slots_per_rank=geo.slots_per_rank),
            gqa_generator_sha256=digest(Path(__file__).read_bytes()), native_extension_name="slora._gqa_paged_bgmv",
            custom_kernel_contract="rank8_rank16_fp16_native_bgmv_prefill_and_decode",
            qualification_stage_at_creation="source_only_no_binary_no_GPU",
            measured_sha256={**prior["measured_sha256"], **{k:digest(v.encode()) for k,v in changed.items()}})
        (out/"measurement_manifest.json").write_text(json.dumps(prior,indent=2,sort_keys=True)+"\n")
        out.rename(dest)
    return prior


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("source","output","model-config"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    print(prepare(args.source,args.output,args.model_config)["gqa_geometry"])
