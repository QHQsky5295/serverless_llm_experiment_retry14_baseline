"""Build the actual author-derived FP16 GQA extension into an exclusive directory.

Run only in the native S-LoRA cu118 environment, at a verified idle boundary, inside
the experiment's memory/CPU limit. No GPU context or model is needed for this build.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(root, out):
    root, out = root.resolve(strict=True), out.absolute()
    if out.exists() or out.is_symlink() or root in out.resolve().parents:
        raise ValueError("use a new build directory outside the prepared source view")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or shutil.disk_usage(out.parent).free < 150*2**30:
        raise RuntimeError("build requires masked devices and the inference-host disk reserve")
    busy=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    if busy.strip():
        raise RuntimeError("do not compile concurrently with a physical measurement")
    path=root/"measurement_manifest.json"
    m=json.loads(path.read_bytes())
    if m.get("native_extension_name") != "slora._gqa_paged_bgmv":
        raise ValueError("not a reviewed native GQA source view")
    for k,h in {**m["gqa_sources_sha256"],**m["measured_sha256"]}.items():
        if sha(root/k)!=h:
            raise ValueError("source changed: "+k)
    os.environ.update(MAX_JOBS="1",TORCH_CUDA_ARCH_LIST="8.6")
    env=Path(sys.prefix)
    if not (env/"bin/nvcc").is_file() or Path(os.environ["CUDA_HOME"]).resolve()!=env.resolve():
        raise RuntimeError("select the original S-LoRA Torch/CUDA toolkit")
    import torch
    from torch.utils import cpp_extension
    if torch.version.cuda!="11.8":
        raise ValueError("use the pinned CUDA 11.8 PyTorch environment")
    # Original setup.py enables native half and bfloat16 CUDA operators.
    for flag in ("-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                 "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"):
        if flag in cpp_extension.COMMON_NVCC_FLAGS:
            cpp_extension.COMMON_NVCC_FLAGS.remove(flag)
    out.mkdir(mode=0o700)
    name="_gqa_paged_bgmv"
    cuda=root/"slora/csrc"
    native=cpp_extension.load(name=name,sources=[str(cuda/"lora_ops.cc"),str(cuda/"bgmv/bgmv_all.cu")],
        extra_cflags=["-O2","-g0","-std=c++17"],
        extra_cuda_cflags=["-O2","-std=c++17"],build_directory=str(out),verbose=True)
    binary=Path(native.__file__).resolve(strict=True)
    if binary.parent!=out or not callable(native.dispatch_bgmv):
        raise RuntimeError("compiled artifact does not export the native projection dispatcher")
    report=dict(schema="tc_slora_native_gqa_offdevice_build_v1",binary=str(binary),binary_sha256=sha(binary),
                source_manifest_sha256=sha(path),build_helper_sha256=sha(Path(__file__)),
                python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,arch="sm86",
                compile_jobs=1,serving_runs=0,device_operations=0)
    with (out/"build_receipt.json").open("x") as f:
        json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--view",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    print(build(args.view,args.output)["binary_sha256"])
