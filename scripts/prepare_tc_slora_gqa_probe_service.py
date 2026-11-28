"""Project the original S-LoRA 100-offer harness onto the physically qualified 3B native pager."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PARENT = '8143500b65a79abfb9ba96e59c1b445e1c11188fecc1fae99a3349c9b49c7ad8'
RUNNER = 'replay_vllm_engine_trace.py'  # Historical transport filename; this backend is S-LoRA.
RPC = 'slora/server/router/model_infer/model_rpc.py'
ENGINE = 'slora/models/peft/lora_unordered_batch_infer.py'
PROBE = 'slora/server/tc_gqa_probe.py'
EXT = 'slora/_gqa_paged_bgmv.so'
LAYOUT = 'tp1_gqa_paired_pages_v1'
RPC_SHA = 'b199c088c293c91ff0a9fd2c0fc4b41c841f571912436f04f01437f58f8ed921'
ENGINE_SHA = 'c0e8d88a28e3ce52f339e0c16e37a97bdbf30317cd4c376d75ca0f641f8cb8d1'
HISTORICAL = {RUNNER:'f782630a041f36345426a0ed4f659223e913b909152a05b0ac2499f0929443af',
 'ieee_tc_serverless_measurement.py':'78a240b108db64a2b69a65f5374dda9f31d472ae4ce365b338491a4ff63e13fe',
 'native_stream_timing.py':'4d7908552191313be34ffe864065d5549049f7593b10170a9bf7613c4c0fa76e',
 'replay_openai_trace.py':'1fbc1be882ec459f394b403fa3de264dad96d9d80dbb959ba4bd81d1f27827ca',
 'summarize_serverlessllm_replay.py':'abd058ef46e2d42ded855867edd2422cf85d4131bbb08170203d2a9399f89311',
 'prepare_ieee_tc_serverless_stack.py':'c9989485417c71d5a1bbd3b9bef6c5640fc0f4aec4be7f6f293b3f6b212191f2'}


def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def read(p):return json.loads(p.read_bytes())


def once(s, old, new):
    if s.count(old)!=1:raise ValueError('historical injection site changed: '+old)
    return s.replace(old,new)


def projected(root, tools):
    mp=root/'measurement_manifest.json'
    if (sha(mp)!=PARENT or sha(root/RPC)!=RPC_SHA or sha(root/ENGINE)!=ENGINE_SHA
            or any(sha(tools/n)!=h for n,h in HISTORICAL.items())):
        raise ValueError('not the frozen D1430 harness plus reviewed D1437 source')
    m=read(mp)
    if (m['host_layout']!=LAYOUT or m['input_mode']!='canonical_token_ids_v1'
            or m['qualification_stage_at_creation']!='source_only_no_binary_no_GPU'
            or m['gqa_geometry']!={'hidden':3072,'page':1024,'slots_per_rank':12}
            or (root/EXT).exists() or (root/EXT).is_symlink()):
        raise ValueError('parent must remain a source-only read-only view')
    rpc = once((root/RPC).read_text(), '        logits = engine.forward(**kwargs)\n',
               '        from slora.server.tc_gqa_probe import observed_forward\n'
               '        logits = observed_forward(self, engine, kwargs)\n')
    old = (tools/RUNNER).read_text()
    runner = once(old, "cfg.get('host_layout') not in ('native_v1', 'packed_views_v1')",
                  "cfg.get('host_layout') not in ('native_v1', 'packed_views_v1', '"+LAYOUT+"')")
    anchor = "        raise ValueError('S-LoRA source view helper/layout/lifecycle identity differs')\n"
    runner = once(runner, anchor, anchor+
        "    if cfg['host_layout'] == 'tp1_gqa_paired_pages_v1':\n"
        "        ext = 'slora/_gqa_paged_bgmv.so'\n"
        "        proof = Path(manifest['signed_native_release'])\n"
        "        if (cfg['native_args']['bmm'] is not False or cfg['input_mode'] != 'canonical_token_ids_v1'\n"
        "                or manifest['qualification_stage_at_creation'] != 'native_CUDA_passed_service_prefix_only'\n"
        "                or _sha(proof) != manifest['signed_native_release_sha256']\n"
        "                or (root/ext).resolve(strict=True) != Path(manifest['signed_native_binary'])\n"
        "                or _load_json(proof)['binary_sha256'] != manifest['measured_sha256'][ext]):\n"
        "            raise ValueError('S-LoRA paging source, numerical release or native binary mismatch')\n")
    witness = (HERE/'ieee_tc_slora_gqa_serving_witness.py').read_text()
    for nm,src in ((RPC,rpc),(RUNNER,runner),(PROBE,witness)):ast.parse(src,filename=nm)
    return {RPC:rpc, RUNNER:runner, PROBE:witness}


def qualified(root, stage, host):
    closed=stage/'closed.json'; d=stage/'signed_cuda.json'; b=stage/'build/build_receipt.json'; r=stage/'gpu_launch.json'
    c,dev,build,release,h=map(read,(closed,d,b,r,host))
    binary=Path(build['binary']).resolve(strict=True); checks=dev['checks']
    if not (sha(root/'measurement_manifest.json')==PARENT==dev['source_manifest_sha256']==h['source_manifest_sha256']==build['source_manifest_sha256']
            and c['run']=='D1437' and sha(d)==c['signed_check_sha256'] and sha(r)==c['physical_release_sha256']
            and binary==stage.resolve()/'build/_gqa_paged_bgmv.so' and sha(binary)==c['binary_sha256']==dev['binary_sha256']==build['binary_sha256']
            and dev['checker_sha256']==h['checker_sha256'] and dev['physical_paired_cells']==h['physical_paired_cells']==[96,192]
            and c['serving_runs']==dev['serving_runs']==h['serving_runs']==0 and len(checks)==16 and h['checks']==checks
            and dev['device']=='cuda' and dev['native_cuda_executed'] is True and h['device']=='cpu' and h['native_cuda_executed'] is False
            and not any(x['mismatches'] for x in checks) and sum(x['expand_values']+x['shrink_values'] for x in checks)==123808
            and build['cuda']=='11.8' and build['arch']=='sm86' and release['pass'] is True and release['service_returncode']==0
            and release['native_gpu_context_release_confirmed'] is True and release['service_path_removed'] is True):
        raise ValueError('native CUDA and identical independent host projection checks and release required')
    return binary, {str(f):sha(f) for f in (closed,d,b,r,host)}


def prepare(root, original, stage, host, dest):
    root=root.resolve(strict=True); original=original.resolve(strict=True); dest=dest.absolute()
    if (dest.exists() or dest.is_symlink() or any(d==dest or d in dest.parents or dest in d.parents
            for d in (root,original,stage.resolve(strict=True)))):
        raise ValueError('use an exclusive empty destination outside all existing inputs')
    src=projected(root,original); binary,proof=qualified(root,stage,host)
    m=read(root/'measurement_manifest.json')
    for k,h in m['measured_sha256'].items():
        if sha(root/k)!=h:raise ValueError('parent source drift: '+k)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        capsule=Path(tmp)/'capsule';tools=capsule/'baseline/scripts';view=capsule/'measured_slora'
        tools.mkdir(parents=True);view.mkdir()
        for k in HISTORICAL:
            if k==RUNNER:(tools/k).write_text(src[k])
            else:(tools/k).symlink_to(original/k)
        for parent,dirs,files in os.walk(root/'slora'):
            dirs[:]=[d for d in dirs if d!='__pycache__']
            rel=Path(parent).relative_to(root); (view/rel).mkdir(parents=True,exist_ok=True)
            for f in files:
                k=str(rel/f)
                if k not in (RPC,PROBE,EXT) and not f.endswith('.pyc'):(view/k).symlink_to(root/k)
        (view/'faaslora').symlink_to((root/'faaslora').resolve(strict=True),target_is_directory=True)
        for k in (RPC,PROBE):(view/k).write_text(src[k])
        (view/EXT).symlink_to(binary)
        m.update(source_view=str(dest/'measured_slora'),helper_path=str(dest/'baseline/scripts/ieee_tc_serverless_measurement.py'),
                 qualification_stage_at_creation='native_CUDA_passed_service_prefix_only',
                 parent_gqa_manifest_sha256=PARENT, signed_native_release=str(stage/'closed.json'),
                 signed_native_release_sha256=proof[str(stage/'closed.json')], signed_native_binary=str(binary),
                 numerical_release_sources=proof, host_representation_changed=True, performance_run_authorized=False,
                 host_layout_scope='single-copy paired storage; real serving prefix to be measured, not a performance row',
                 measured_sha256={**m['measured_sha256'], **{k:sha(view/k) for k in (RPC,PROBE,EXT)}})
        (view/'measurement_manifest.json').write_text(json.dumps(m,sort_keys=True,indent=2)+'\n')
        capsule.rename(dest)
    return m


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('source','historical-scripts','closed-stage','host-check','output'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();prepare(a.source,a.historical_scripts,a.closed_stage,a.host_check,a.output)
