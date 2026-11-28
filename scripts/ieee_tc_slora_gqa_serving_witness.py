"""Prefix correctness probe only. Observe the first real prefill/decode without synchronizing the GPU."""
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def projection(engine, stage, index, args):
    y, x, w, start, length, loc, bins, proj, scale = args
    mem = engine.infer_adapter
    expand = bool(index % 2)
    p = index // 2
    # The author code supplies physical layer-zero page matrices and the live pool tables.
    pool = mem.mem_manager
    page = (pool.value_buffer if expand else pool.key_buffer)[0]
    width = (3072,1024,1024,3072)[p]
    rank = engine.max_lora_dim
    inputs, outputs = (rank,width) if expand else (3072,rank)
    rows = x.shape[0]
    if (rank not in (8,16) or proj != p or rows <= 0 or tuple(x.shape)!=(rows,inputs)
            or tuple(y.shape)!=(rows,outputs) or not w.is_cuda or not x.is_cuda or not y.is_cuda
            or len(w.shape)!=3 or tuple(w.shape[1:])!=(8,128) or w.data_ptr()!=page.data_ptr()
            or start is not mem.a_start or length is not mem.a_len or loc is not mem.a_loc
            or scale is not mem.a_scaling or bins is not (engine.batch_req_bins if stage=='prefill' else engine.req_bins)
            or bins.numel()!=rows):
        raise ValueError('the actual native dispatch did not use this layer, geometry and unified LoRA/KV pool')
    return dict(projection='qkvo'[p],direction='expand' if expand else 'shrink',rows=rows,
                input_width=inputs,output_width=outputs,paired_cell_shape=list(w.shape[1:]),
                native_rank_width=rank,shared_physical_page=True,live_index_and_scaling_tables=True)


def observed_forward(server, engine, kwargs):
    stage = 'prefill' if kwargs['is_prefill'] else 'decode'
    if stage in getattr(server,'_tc_gqa_completed',()):
        return engine.forward(**kwargs)
    module=importlib.import_module('slora.models.peft.lora_unordered_batch_infer')
    native=importlib.import_module('slora._gqa_paged_bgmv')
    cfg=read(os.environ['FAASLORA_TC_SLORA_WORKER_CONFIG'])
    mpath=Path(cfg['source_view'])/'measurement_manifest.json'
    manifest=read(mpath); binary=Path(native.__file__).resolve(strict=True)
    ext='slora/_gqa_paged_bgmv.so'; index=int(os.environ['FAASLORA_TC_SLORA_WORKER_INDEX'])
    out=Path(cfg['output']); pointer=read(out/('worker_%d.native_ready.json'%index))
    rpath=out/'worker_receipts'/(pointer['tc_worker_receipt_id']+'.json'); r=read(rpath)
    ranks=Counter((a.r,a.tc_paired_slots) for a in server.adapters if a is not None)
    if (type(engine) is not module.LoraUnorderedBatchInfer or module.dispatch_bgmv is not native.dispatch_bgmv
            or engine.infer_adapter is not server.infer_adapter or engine.infer_adapter.mem_manager is not server.model.mem_manager
            or ranks!={(8,96):350,(16,192):150} or cfg['host_layout']!='tp1_gqa_paired_pages_v1'
            or cfg['native_args']['bmm'] is not False or sha(mpath)!=cfg['source_view_manifest_sha256']
            or binary!=Path(manifest['signed_native_binary']) or sha(binary)!=manifest['measured_sha256'][ext]
            or sha(rpath)!=pointer['tc_worker_receipt_sha256'] or r['identity']['pid']!=os.getpid()
            or r['index']!=index or r['adapter_count']!=500 or r['source_view_manifest_sha256']!=sha(mpath)):
        raise ValueError('inference path is not the actually qualified TP1 native pager')
    original=native.dispatch_bgmv
    observed=[]
    def witness(*args):
        record=projection(engine,stage,len(observed),args)
        value=original(*args)
        observed.append(record)
        if len(observed)==8:
            module.dispatch_bgmv=original
        return value
    module.dispatch_bgmv=witness
    try:
        result=engine.forward(**kwargs)
    finally:
        module.dispatch_bgmv=original
    if len(observed)!=8:
        raise ValueError('all four native dispatch pairs must be seen in the first actual forward')
    row=dict(stage=stage, index=index, worker_ready_sha256=sha(rpath), identity=r['identity'], clock_id=r['clock_id'],
             binary_sha256=sha(binary), source_manifest_sha256=sha(mpath), actual_engine=type(engine).__module__+'.'+type(engine).__name__,
             pool_inventory={'r8_cells96':350,'r16_cells192':150}, dispatches=observed,
             semantics='first native forward returned; no GPU synchronization, timer or standalone-performance estimate')
    with (out/('worker_%d.gqa_%s.json'%(index,stage))).open('x') as f:
        json.dump(row,f,sort_keys=True);f.write('\n')
    if not hasattr(server,'_tc_gqa_completed'):
        server._tc_gqa_completed=set()
    server._tc_gqa_completed.add(stage)
    return result
