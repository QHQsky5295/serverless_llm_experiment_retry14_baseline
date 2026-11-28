"""Machine adaptation for a qualified complete static SMLM pool, not a routing policy."""
from pathlib import Path

POLICY = 'native_static_rank_shards_streamed_initialization_v1'
RULE = 'static_homogeneous_native_rank_then_id_v1'
REFINED_POLICY = 'native_static_rank_refinement_streamed_initialization_v1'
REFINED_RULE = 'static_homogeneous_rank_largest_group_sorted_id_stripes_v1'
SINGLE_POLICY = 'native_single_mixed_rank_streamed_fixed_batch_v1'
SINGLE_RULE = 'static_single_all_ids_sorted_native_max_rank_v1'


def placement_rule(policy):
    if isinstance(policy, dict):
        if policy.get('policy') == POLICY:
            return RULE
        if policy.get('policy') == REFINED_POLICY:
            return REFINED_RULE
        if policy.get('policy') == SINGLE_POLICY:
            return SINGLE_RULE
    raise ValueError('unknown Loquetier static initialization policy')


def refined_rank_partition(adapters, slots):
    """Split the largest rank group without padding, replication or arrival information."""
    from loquetier_static_init import rank_partition
    groups = rank_partition(adapters)
    all_ids = [aid for _, ids in groups for aid in ids]
    if (not groups or type(slots) is not int or not len(groups) < slots <= len(all_ids)
            or len(set(all_ids)) != len(all_ids)):
        raise ValueError('refinement needs unique adapters and additional nonempty shards')
    parts = [1] * len(groups)
    for _ in range(slots - len(groups)):
        # Reduce the largest current per-shard tenant count; rank breaks ties.
        choices = (i for i, (_, ids) in enumerate(groups) if parts[i] < len(ids))
        i = min(choices, key=lambda i: (-((len(groups[i][1])+parts[i]-1)//parts[i]), groups[i][0]))
        parts[i] += 1
    return [(rank, ids[j::count]) for (rank, ids), count in zip(groups, parts)
            for j in range(count)]


def batch_capacity(calibration, *, live, reserved, free, total):
    # Use the same observed full-context per-request envelope as the original
    # 7B batch-8 witness; account separately for this worker's permanent pool.
    if not 0 < live <= reserved <= total-free or not 0 < free <= total:
        raise ValueError('invalid live, cached or non-framework device accounting')
    if calibration.get('kind') == SINGLE_POLICY:
        # This machine qualification measured short native forwards, not full-context workspace.
        # Keep the original batch ceiling. The free bytes check is necessary, not a guarantee of fit.
        kv = calibration['full_batch_kv_bytes']
        if type(kv) != int or kv <= 0 or free < kv:
            raise ValueError('not enough observed free device memory for the original full-batch KV alone')
        return dict(batch=calibration['candidate_batch_size'], live_bytes=live, reserved_bytes=reserved,
                    free_bytes=free, total_bytes=total, full_batch_kv_bytes=kv, kind=SINGLE_POLICY)
    outside = max(total-free-reserved, calibration['observed_nonallocator_bytes'])
    fragmentation = max(reserved-live, calibration['observed_fragmentation_bytes'])
    per = calibration['per_request_accounted_bytes']
    if per <= 0 or not 0 < calibration['candidate_batch_size']:
        raise ValueError('invalid native workspace calibration')
    available = total-outside-fragmentation-live
    cap = min(calibration['candidate_batch_size'], available//per)
    if cap < 1:raise ValueError('full static Loquetier worker has no full-context request capacity')
    return dict(batch=cap, available_bytes=available, per_request_bytes=per,
                outside_bytes=outside, fragmentation_bytes=fragmentation, live_bytes=live,
                reserved_bytes=reserved, free_bytes=free, total_bytes=total)


def evidence(cfg, plan, read, sha):
    from loquetier_static_init import rank_partition
    policy=cfg.get('static_initialization')
    if policy is None:
        return None
    rule=placement_rule(policy)
    if (cfg.get('inference_capacity') is not None
        or plan.get('sharding_rule')!=rule or cfg['native_args']['dtype']!='float16'
        or sha(Path(__file__).with_name('loquetier_static_init.py'))!=policy['builder_sha256']):
        raise ValueError('wrong Loquetier builder or conflicting static capacity protocols')
    p=Path(policy['evidence'])
    if not p.is_absolute() or sha(p)!=policy['evidence_sha256']:raise ValueError('unbound native qualification')
    proof=read(p)
    if rule==SINGLE_RULE:
        return single_mixed_capacity(cfg,plan,policy,p,proof,read,sha)
    ranks=rank_partition(plan['adapters'])
    expected=ranks
    if rule==REFINED_RULE:
        devices=cfg.get('gpu_ids')
        if (not isinstance(devices,list) or any(type(d) is not int or d < 0 for d in devices)
                or len(set(devices))!=len(devices)):
            raise ValueError('refinement requires distinct physical devices')
        expected=refined_rank_partition(plan['adapters'],len(devices))
    if (not proof['released'] or not proof['all_native_checks_passed']
        or proof['builder_sha256']!=policy['builder_sha256'] or proof['pool_sha256']!=plan['pool_index_sha256']
        or proof['native_kernel_sha256']!=cfg['native_kernel_sha256']
        or [(s['native_max_rank'],s['adapter_ids']) for s in plan['shards']]!=expected
        or [[rank,len(ids)] for rank,ids in ranks]!=proof['shard_counts']
        or plan.get('batch_size')!=cfg['native_args']['batch_size']
        or proof['capacity_model']['candidate_batch_size']!=cfg['native_args']['batch_size']
        or proof['capacity_model']['context_tokens']!=cfg['native_args']['context_tokens']):
        raise ValueError('qualified native pool, static rank placement or request envelope differs')
    return proof['capacity_model']


def single_mixed_capacity(cfg,plan,policy,path,closed,read,sha):
    """The single static owner was qualified on this exact mixed GQA pool; no 7B capacity calibration."""
    stage=path.parent
    reg_path=Path(policy['qualification_protocol'])
    if not reg_path.is_absolute() or sha(reg_path)!=policy['qualification_protocol_sha256']:
        raise ValueError('single-card qualification protocol differs')
    reg=read(reg_path); native=stage/'native.json'; release=stage/'launch.json'
    if sha(native)!=closed['native_sha256'] or sha(release)!=closed['physical_release_sha256']:
        raise ValueError('unbound native model or release')
    v=read(native); end=read(release)
    shards=plan['shards']; ids=sorted(a['id'] for a in plan['adapters'])
    if (len(shards)!=1 or len(cfg['gpu_ids'])!=1 or len(ids)!=500 or len(set(ids))!=500
        or reg['logical_ids']!=ids or shards[0]['adapter_ids']!=ids or shards[0]['adapter_count']!=len(ids)
        or closed['physical_devices']!=1 or closed['native_two_token_forwards']!=500 or closed['performance_run'] is not False
        or not (end['pass'] and end['native_gpu_context_release_confirmed'] and end['service_path_removed'] and end['service_returncode']==0)
        or not (v['registered_sha256']==sha(reg_path) and v['run']==reg['run'] and v['performance_run'] is False)
        or not (v['ready_ids']==v['matched_class_reference_ids']==closed['ready_ids']==500 and v['modules']==closed['static_modules']==112)
        or v['rank']!=reg['prepared_rank'] or v['rank']!=shards[0]['native_max_rank']
        or v['native_tensor_fingerprints']!=v['original_fingerprints'] or v['prompt_request']!=reg['prompt_request']
        or reg['pool_sha256']!=plan['pool_index_sha256'] or reg['model']!=plan['base_model']
        or reg['native_kernel_sha256']!=cfg['native_kernel_sha256'] or policy['builder_sha256'] not in
            [h for name,h in reg['sources'].items() if Path(name).name=='native_init.py']
        or cfg['native_args']['batch_size']!=plan['batch_size'] or cfg['native_args']['context_tokens']!=plan['context_tokens']
        or len(v['all_native_output_tokens'])!=len(ids) or set(v['all_native_output_tokens'])!=set(ids)):
        raise ValueError('one-card qualification does not cover the actual full static pool/kernel')
    by={a['id']:(a['config_sha256'],a['frozen_payload_sha256']) for a in plan['adapters']}
    refs={by[k]:x for k,x in v['original_tokens'].items()}
    if (set(v['original_tokens'])!=set(reg['representatives']) or len(refs)!=len(reg['representatives'])
        or any(type(x)!=list or len(x)!=reg['greedy_tokens_per_id'] or not all(type(i)==int and i>=0 for i in x) for x in refs.values())
        or set(refs)!=set(by.values()) or any(v['all_native_output_tokens'][k]!=refs[by[k]] for k in ids)):
        raise ValueError('single-card model did not generate its native reference tokens for every adapter')
    # No extra prompt limit: identical to the measured three-card 3B worker.
    return dict(kind=SINGLE_POLICY,candidate_batch_size=plan['batch_size'],prompt_tokens=None,
                context_tokens=plan['context_tokens'],full_batch_kv_bytes=shards[0]['full_context_kv_bytes'])
