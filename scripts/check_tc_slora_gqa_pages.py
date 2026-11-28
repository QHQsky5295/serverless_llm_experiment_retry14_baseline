"""Same signed, fragmented-page oracle on CPU or on the actual native extension.

CPU observes the new host pack/scatter and emulates reads; CUDA mode *requires*
the separately built binary. Neither mode loads model weights or constitutes a serving run.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exercise(root, *, binary=None):
    import torch
    m = json.loads((root/"measurement_manifest.json").read_bytes())
    name = "slora/tc_gqa_pages.py"
    if sha(root/name) != m["measured_sha256"][name]:
        raise ValueError("unverified runtime page helper")
    rt = module("tc_measured_gqa_pages", root/name)
    if binary is not None:
        compile_rec = json.loads((binary.parent/"build_receipt.json").read_bytes())
        if (compile_rec["binary_sha256"] != sha(binary) or compile_rec["binary"] != str(binary)
                or compile_rec["source_manifest_sha256"] != sha(root/"measurement_manifest.json")):
            raise ValueError("native binary is not bound to this source view")
        if torch.cuda.device_count() != 1:
            raise ValueError("for native qualification assign exactly one idle GPU")
        dispatch = module("_gqa_paged_bgmv", binary).dispatch_bgmv
    device = torch.device("cuda" if binary is not None else "cpu")
    cfg = dict(hidden_size=3072, num_attention_heads=24, num_key_value_heads=8)
    geo = rt.Layout.from_config(cfg)
    gen = torch.Generator().manual_seed(431629)
    def signed(shape, divisor):
        return torch.randint(-2,3,shape,generator=gen,dtype=torch.int16).float().div_(divisor).half()
    ranks, scales = (8,16), (0.5,2.)
    lens = [geo.slots(r) for r in ranks]
    starts = [0, lens[0]]
    n = sum(lens)+41
    ids = torch.randperm(n,generator=gen)
    active, guard = ids[:sum(lens)], ids[sum(lens):]
    if not torch.any(active[1:] != active[:-1]+1):
        raise ValueError("non-fragmented control")
    sentinel = -7.25
    key, val = [torch.full((n,geo.kv_heads,geo.hidden//geo.heads),sentinel,dtype=torch.float16,device=device) for _ in range(2)]
    control, unique_storages, packed_bytes = {}, [], []
    for ai, r in enumerate(ranks):
        weights = {}
        layer = SimpleNamespace(network_config=cfg,world_size_=1,lora_config={"r":r},layer_num_=6)
        for p, proj in enumerate("qkvo"):
            a, b = signed((r,geo.hidden),8), signed((geo.output(p),r),4)
            for letter,t in (("A",a),("B",b)):
                weights[f"base_model.model.model.layers.6.self_attn.{proj}_proj.lora_{letter}.weight"] = t
            control[ai,p] = (a,b)
        rt.pack_layer(layer,weights,pin=binary is not None)
        packed=layer.w_combined_home
        def storage(t):
            return t.untyped_storage().data_ptr()
        unique_storages.append(len({storage(packed)} | {storage(getattr(layer,f"{p}_lora_{s}_home"))
                                             for p in "qkvo" for s in "AB"}))
        packed_bytes.append(packed.numel()*packed.element_size())
        assert unique_storages[-1] == 1
        a = SimpleNamespace(layers=[layer])
        loc = active[starts[ai]:starts[ai]+lens[ai]].to(device)
        for side,pool in enumerate((key,val)):
            rt.copy_side([pool],a,loc,side)
        for proj in (1,2):
            pitch=lens[ai]//4
            assert (val[loc[proj*pitch+r:(proj+1)*pitch]]==0).all().item()
    for pool in (key,val):
        assert (pool[guard.to(device)] == sentinel).all().item()
    loc_dev=active.to(device)
    st_dev=torch.tensor(starts,device=device)
    len_dev=torch.tensor(lens,device=device)
    scale_dev=torch.tensor(scales,dtype=torch.float16,device=device)
    output=[]
    # rank-8-only, rank-16-only and mixed occupancy; repeat IDs like the native prefill bin map.
    for label,rows in (("single_r8",[0]),("single_r16",[1]),("mixed_decode",[1,0,1,0]),
                       ("repeated_prefill",[0,0,0,1,1,0,1,1,1])):
        batch=len(rows)
        maxr=max(ranks[i] for i in rows)
        bins=torch.tensor(rows,device=device)
        x=torch.zeros((batch,geo.hidden),dtype=torch.float16)
        for row in range(batch):
            idx=torch.randperm(geo.hidden,generator=gen)[:37]
            x[row,idx]=signed((len(idx),),2)
        for proj in range(4):
            y_base=signed((batch,geo.output(proj)),8)
            er=torch.zeros((batch,maxr),dtype=torch.float16)
            ey=y_base.clone()
            for row,ai in enumerate(rows):
                a,b=control[ai,proj]
                er[row,:ranks[ai]]=(a.float() @ x[row].float()).half()
                ey[row]=(ey[row].float()+b.float() @ er[row,:ranks[ai]].float()*scales[ai]).half()
            if binary is None:
                # Reassemble from the same actually scattered physical pool, using independent
                # per-element page+offset reads, not the original logical matrices.
                actual=torch.zeros_like(er)
                got=y_base.clone()
                for row,ai in enumerate(rows):
                    pitch=lens[ai]//4
                    base=starts[ai]+proj*pitch
                    def gather(pool,shape):
                        f=torch.arange(shape[0]*shape[1])
                        return pool.view(-1,geo.page)[active[base+f//geo.page],f%geo.page].view(shape)
                    a=gather(key,(ranks[ai],geo.hidden))
                    b=gather(val,(geo.output(proj),ranks[ai]))
                    assert torch.equal(a,control[ai,proj][0]) and torch.equal(b,control[ai,proj][1])
                    actual[row,:ranks[ai]]=(a.float() @ x[row].float()).half()
                    got[row]=(got[row].float()+b.float() @ actual[row,:ranks[ai]].float()*scales[ai]).half()
            else:
                actual=torch.zeros((batch,maxr),dtype=torch.float16,device=device)
                got=y_base.to(device)
                dispatch(actual,x.to(device),key,st_dev,len_dev,loc_dev,bins,proj,scale_dev)
                dispatch(got,actual,val,st_dev,len_dev,loc_dev,bins,proj,scale_dev)
                torch.cuda.synchronize()
                actual,got=actual.cpu(),got.cpu()
            assert torch.equal(actual,er), (label,proj,"A",(actual.float()-er.float()).abs().max().item())
            assert torch.equal(got,ey), (label,proj,"B",(got.float()-ey.float()).abs().max().item())
            assert torch.count_nonzero(ey!=y_base).item() > 0
            output.append(dict(batch=label,projection="qkvo"[proj],rows=batch,
                               shrink_values=er.numel(),expand_values=ey.numel(),mismatches=0))
    return dict(schema="tc_slora_native_gqa_page_check_v1",device=str(device),
        native_cuda_executed=binary is not None,serving_runs=0,model_tokens_generated=0,
        source_manifest_sha256=sha(root/"measurement_manifest.json"),checker_sha256=sha(Path(__file__)),
        binary_sha256=None if binary is None else sha(binary),physical_paired_cells=lens,
        guard_cells_untouched=len(guard),standalone_controls_not_serving_inputs=True,
        unique_host_storages_per_layer=unique_storages,host_packed_bytes_per_layer=packed_bytes,
        checks=output)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--view",type=Path,required=True)
    p.add_argument("--binary",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError("preserve previous check")
    out=exercise(args.view.resolve(strict=True),binary=None if args.binary is None else args.binary.resolve(strict=True))
    with args.output.open("x") as f:
        json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print(f"{out['device']}: {len(out['checks'])} projection/batch cases, "
          f"{sum(r['shrink_values']+r['expand_values'] for r in out['checks'])} checked values; no serving result")
