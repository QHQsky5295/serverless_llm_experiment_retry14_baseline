"""CPU-only: the actual projected S-LoRA methods versus Transformers' Llama 3 RoPE."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


ROOT = Path(__file__).resolve().parents[1]
NATIVE = Path(os.getenv('IEEE_TC_SLORA_SOURCE', ROOT/'repos/S-LoRA'))
APP = Path(os.getenv('IEEE_TC_APP', '/home/qhq/serverless_llm_experiment_retry14_baseline'))
CONFIG = APP/'models/LLM-Research--Llama-3.2-3B-Instruct/config.json'
spec = importlib.util.spec_from_file_location('slora_tc_view', ROOT/'scripts/prepare_ieee_tc_serverless_stack.py')
view = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view)


def cpu_methods(text):
    src, = [c for c in ast.parse(text).body if isinstance(c, ast.ClassDef) and c.name == 'LlamaTpPartModel']
    funcs = [f for f in src.body if isinstance(f, ast.FunctionDef) and
             (f.name == '_init_to_get_rotary' or f.name.startswith('_tc_'))]
    env = {'torch':torch, 'os':os}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<source-view-rotary>', 'exec'), env)
    return type('CpuPort', (), {f.name:env[f.name] for f in funcs})()


def numerical_check(native, config):
    cfg = json.loads(config.read_bytes())
    name, new, old_sha = view.slora_llama3_rotary_source(native, config)
    before=(native/name).read_text()
    newmod,oldmod = cpu_methods(new),cpu_methods(before)
    dim=cfg['hidden_size']//cfg['num_attention_heads']; probe=dict(cfg,max_sequence_length=16)
    # Shortening only the buffer extent keeps the actual frequency map and native
    # sin/cos/FP16 casts. The verification neither uses a GPU nor allocates the full table.
    for impl in (newmod,oldmod):impl.head_dim_,impl.config=dim,probe
    independent, amplitude=ROPE_INIT_FUNCTIONS['llama3'](SimpleNamespace(**cfg),device=torch.device('cpu'))
    freq=newmod._tc_llama3_rotary_frequencies()
    original=1.0/(cfg['rope_theta']**(torch.arange(0,dim,2).float()/dim))
    linear=original/cfg['rope_scaling']['factor']
    positions=torch.arange(1024);phase=torch.outer(positions.float(),independent)
    ref_c,ref_s=(torch.cos(phase)*amplitude).half(),(torch.sin(phase)*amplitude).half()
    with patch.object(torch.Tensor,'cuda',lambda self:self),patch.dict(os.environ,{'SLORA_NTK_ALPHA':'1'}):
        oldmod._init_to_get_rotary();newmod._init_to_get_rotary()
    def table_err(impl):
        return max((impl._cos_cached[positions]-ref_c).abs().max().item(),
                   (impl._sin_cached[positions]-ref_s).abs().max().item())
    return dict(frequency_pairs=dim//2,observed_positions=len(positions),
        old_mismatched_frequencies=int((~torch.isclose(linear,independent,atol=1e-10,rtol=1e-6)).sum()),
        corrected_mismatched_frequencies=int((~torch.isclose(freq,independent,atol=1e-10,rtol=1e-6)).sum()),
        highest_frequency=dict(old=linear[0].item(),reference=independent[0].item(),corrected=freq[0].item()),
        max_absolute_old_vs_reference_fp16_table_error=table_err(oldmod),
        max_absolute_corrected_vs_reference_fp16_table_error=table_err(newmod),
        unmodified_source_sha256=old_sha,corrected_source_sha256=hashlib.sha256(new.encode()).hexdigest(),
        changed_model_files=[name])


class SourceProjection(unittest.TestCase):
    def test_legacy_entries_keep_their_original_source(self):
        with TemporaryDirectory() as td:
            plain=Path(td)/'old';fixed=Path(td)/'new'
            kw=dict(host_layout='native_v1',worker_lifecycle=True,input_mode='canonical_token_ids_v1')
            a=view.prepare_slora_measurement_view(NATIVE,plain,APP,**kw)
            b=view.prepare_slora_measurement_view(NATIVE,fixed,APP,model_config=CONFIG,**kw)
            rel='slora/models/llama/model.py'
            self.assertTrue((plain/rel).is_symlink());self.assertFalse((fixed/rel).is_symlink())
            self.assertNotIn('model_compatibility',a)
            self.assertEqual(a['measured_sha256'],{k:v for k,v in b['measured_sha256'].items() if k!=rel})
            self.assertEqual(b['original_rotary_sha256'],hashlib.sha256((plain/rel).read_bytes()).hexdigest())
            self.assertEqual(b['model_config_sha256'],hashlib.sha256(CONFIG.read_bytes()).hexdigest())
            self.assertEqual(b['measured_sha256'][rel],hashlib.sha256((fixed/rel).read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):view.prepare_slora_measurement_view(NATIVE,fixed,APP,model_config=CONFIG)

    def test_matches_independent_reference_at_all_frequency_pairs(self):
        result=numerical_check(NATIVE,CONFIG)
        self.assertGreater(result['old_mismatched_frequencies'],0)
        self.assertEqual(result['corrected_mismatched_frequencies'],0)
        self.assertGreater(result['max_absolute_old_vs_reference_fp16_table_error'],1)
        self.assertLessEqual(result['max_absolute_corrected_vs_reference_fp16_table_error'],.001)

    def test_rejects_unrelated_model_configuration(self):
        cfg=json.loads(CONFIG.read_bytes());cfg['rope_scaling']=None
        with TemporaryDirectory() as td:
            f=Path(td)/'config.json'; f.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):view.slora_llama3_rotary_source(NATIVE,f)


if __name__=='__main__':unittest.main()
