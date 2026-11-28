"""No GPU: exercise the actual generated queue, allocator/load path, and negative selectors."""
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import ieee_tc_slora_gqa_pages as rt
import prepare_tc_slora_gqa_pages as generator


class Geometry(unittest.TestCase):
    def test_geometry_and_mode(self):
        geo=rt.Layout.from_config(dict(hidden_size=3072,num_attention_heads=24,num_key_value_heads=8))
        self.assertEqual((geo.page,geo.slots(8),geo.slots(16)),(1024,96,192))
        with self.assertRaises(ValueError):
            geo.slots(64)
        with self.assertRaises(ValueError):
            rt.Layout.from_config(dict(hidden_size=3072,num_attention_heads=24,num_key_value_heads=7))
        flags=dict.fromkeys(("enable_abort","bmm","dummy","no_lora_swap","no_lora","no_lora_compute","no_kernel","no_mem_pool"),False)
        p=SimpleNamespace(scheduler="slora",swap=True,batch_num_adapters=None,**flags)
        rt.require_native_mode(p,1)
        with self.assertRaises(ValueError):
            rt.require_native_mode(p,2)
        for flag in flags:
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                rt.require_native_mode(SimpleNamespace(**(vars(p)|{flag:True})),1)


def extract(text, clsname, glob):
    tree=ast.parse(text)
    c,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==clsname]
    # Keep exactly the author's class/method bodies (including native alloc/free).
    # Resolve annotation names lazily so the baseline's web server is not imported.
    mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),c],type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod),f"<measured-{clsname}>","exec"),glob)
    return glob[clsname]


@unittest.skipUnless(os.environ.get("TC_SLORA_GQA_VIEW"),"provide the measured source view")
class MeasuredClasses(unittest.TestCase):
    view=Path(os.environ.get("TC_SLORA_GQA_VIEW","."))
    def test_new_native_source_keeps_reference_and_uses_only_qualified_calls(self):
        m=json.loads((self.view/"measurement_manifest.json").read_bytes())
        parent=Path(m["parent_corrected_view"])
        geo=rt.Layout.from_config(dict(hidden_size=3072,num_attention_heads=24,num_key_value_heads=8))
        generated=generator.sources(parent,geo)
        for k,s in generated.items():
            self.assertEqual((self.view/k).read_text(),s)
            self.assertEqual(hashlib.sha256(s.encode()).hexdigest(),m["measured_sha256"][k])
        self.assertEqual((self.view/generator.ROTARY).resolve(),(parent/generator.ROTARY).resolve())
        native=generated[generator.ENGINE]
        self.assertIn("from slora._gqa_paged_bgmv import dispatch_bgmv",native)
        self.assertNotIn("from slora._kernels import dispatch_bgmv",native)
        self.assertIn("self.max_lora_dim >= 64",native)
        self.assertNotIn("bmm_infer",native)
        k=generated[generator.IMPL]
        self.assertEqual(k.count("tc_gqa::page_address("),3)
        self.assertEqual(k.count("if (threadIdx.x == 0) y_warpwise[threadIdx.y] ="),2)
        self.assertNotIn("W + idx * feat_in",k)
        with self.assertRaises(FileExistsError):
            generator.prepare(parent,self.view,parent/"measurement_manifest.json")

    def test_schedule_physical_slots_without_changing_demand_rule(self):
        import numpy as np
        Q=extract((self.view/generator.QUEUE).read_text(),"ReqQueue",dict(np=np))
        rank={"a":8,"b":16}
        def can(cap,requests):
            q=Q(cap,1024,8);q.tc_slots_per_rank=12
            q._init_cache_list(None,rank)
            decisions=[bool(q._can_add_new_req(SimpleNamespace(input_len=20,max_output_len=10,adapter_dir=x),rank)) for x in requests]
            return decisions,q.adapter_size
        # The original strict '<' at the exact token budget remains strict.
        self.assertEqual(can(126,"a"),([False],96))
        self.assertEqual(can(127,"a"),([True],96))
        self.assertEqual(can(157,"aa"),([True,True],96))
        self.assertEqual(can(348,"ab"),([True,False],288))
        self.assertEqual(can(349,"ab"),([True,True],288))
        q=Q(349,1024,8);q.tc_slots_per_rank=12
        req=lambda name:SimpleNamespace(input_len=20,output_ids=[1],max_output_len=10,adapter_dir=name)
        q._init_cache_list(SimpleNamespace(reqs=[req("a"),req("a"),req("b")]),rank)
        self.assertEqual(q.adapter_size,288)

    def test_native_physical_allocator_load_and_release(self):
        import torch
        import gc
        # Only tensor *factory device* is changed; no rewrite of allocator/load methods
        # and no imitation of partial Triton compaction (covered by future CUDA execution).
        class Host:
            def __getattr__(self,name):
                f=getattr(torch,name)
                if name not in {"ones","zeros","empty","arange","tensor"}:
                    return f
                def use_host(*args,**kw):
                    if kw.get("device")=="cuda":kw["device"]="cpu"
                    return f(*args,**kw)
                return use_host
        host=Host()
        Alloc=extract((self.view/"slora/common/mem_allocator.py").read_text(),"MemoryAllocator",dict(torch=host,gc=gc))
        glob=dict(torch=host,dataclass=dataclass,Dict=Dict,List=List,Any=Any,
                  MemoryAllocator=Alloc,copy_side=rt.copy_side,__name__=__name__)
        Infer=extract((self.view/generator.INFER).read_text(),"InferAdapter",glob)
        pool=Alloc(329,0,torch.float16,8,128,1)
        # A request first retains 41 scattered real KV cells, leaving *exactly* 288 adapter cells.
        all_ids=pool.alloc(329)
        reserved=torch.arange(0,328,8)
        remain=torch.ones(329,dtype=torch.bool);remain[reserved]=False
        pool.free(all_ids[remain])
        self.assertEqual(pool.can_use_mem_size,288)
        a=Infer.init(pool,None)
        def make(tag,rank):
            packed=torch.full((2,12*rank,8,128),rank,dtype=torch.float16)
            return SimpleNamespace(lora_dir=tag,r=rank,scaling=2.,tc_paired_slots=12*rank,
                                   layers=[SimpleNamespace(w_combined_home=packed)])
        one,two=make("a",8),make("b",16)
        a.load_adapters([one,two])
        self.assertEqual(a.a_len.tolist(),[96,192]);self.assertEqual(a.a_start.tolist(),[0,96])
        self.assertEqual(pool.can_use_mem_size,0)
        self.assertFalse(torch.isin(a.a_loc,reserved).any().item())
        self.assertEqual(a.a_loc.unique().numel(),288)
        self.assertTrue((pool.key_buffer[0][a.a_loc[:96]]==8).all().item())
        self.assertTrue((pool.value_buffer[0][a.a_loc[96:]]==16).all().item())
        a.load_adapters([one])
        self.assertEqual(pool.can_use_mem_size,0)
        a.offload_adapters([])
        self.assertEqual(pool.can_use_mem_size,288)
        self.assertEqual(a.a_len.numel(),0)
        self.assertFalse(pool.mem_state[reserved].any().item())
        pool.free(reserved)
        self.assertEqual(pool.can_use_mem_size,329)


if __name__=="__main__":
    unittest.main()
