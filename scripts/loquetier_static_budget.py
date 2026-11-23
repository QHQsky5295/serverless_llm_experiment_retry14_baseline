"""Machine adaptation for a qualified complete static SMLM pool, not a routing policy."""
from pathlib import Path

POLICY = 'native_static_rank_shards_streamed_initialization_v1'
RULE = 'static_homogeneous_native_rank_then_id_v1'
REFINED_POLICY = 'native_static_rank_refinement_streamed_initialization_v1'
REFINED_RULE = 'static_homogeneous_rank_largest_group_sorted_id_stripes_v1'


def placement_rule(policy):
    if isinstance(policy, dict):
        if policy.get('policy') == POLICY:
            return RULE
        if policy.get('policy') == REFINED_POLICY:
            return REFINED_RULE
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
