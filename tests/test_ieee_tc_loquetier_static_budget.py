"""Test the opt-in, static, input-only representation and the physical workspace rule."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
from loquetier_static_budget import (POLICY, RULE, REFINED_POLICY, REFINED_RULE,
                                    batch_capacity, evidence, refined_rank_partition)
from loquetier_static_init import rank_partition


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class StaticBudget(unittest.TestCase):
    def setUp(self):
        self.env = dict(candidate_batch_size=8, per_request_accounted_bytes=10,
                        observed_nonallocator_bytes=5, observed_fragmentation_bytes=3,
                        context_tokens=1024)

    def test_system_envelope_uses_available_storage(self):
        kw = dict(live=50, reserved=55, free=38, total=100)
        self.assertEqual(batch_capacity(self.env, **kw)['batch'], 3)
        self.assertEqual(batch_capacity(self.env, live=4,reserved=5,free=90,total=100)['batch'],8)
        with self.assertRaises(ValueError):
            batch_capacity(self.env, live=87,reserved=88,free=5,total=100)
        with self.assertRaises(ValueError):
            batch_capacity(self.env, live=50,reserved=80,free=38,total=100)

    def test_legacy_and_malformed_policy(self):
        self.assertIsNone(evidence({}, {}, None, None))
        for bad in ({},False,[]):
            with self.assertRaises(ValueError):
                evidence({'static_initialization':bad},{},None,None)

    def test_immutable_qualification_and_shards(self):
        items = [dict(id=s,native_max_rank=r) for s,r in [('c',16),('b',8),('a',8)]]
        self.assertEqual(rank_partition(items),[(8,['a','b']),(16,['c'])])
        shards = [dict(native_max_rank=r,adapter_ids=ids) for r,ids in rank_partition(items)]
        builder = sha(SCRIPTS/'loquetier_static_init.py')
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'proof.json'
            path.write_text(json.dumps(dict(released=True, all_native_checks_passed=True,
                builder_sha256=builder, pool_sha256='pool', native_kernel_sha256='kernel',
                shard_counts=[[8,2],[16,1]],capacity_model=self.env)))
            cfg = dict(native_args=dict(dtype='float16',batch_size=8,context_tokens=1024),
                native_kernel_sha256='kernel', static_initialization=dict(policy=POLICY,
                builder_sha256=builder, evidence=str(path), evidence_sha256=sha(path)))
            plan = dict(sharding_rule=RULE,batch_size=8,adapters=items,shards=shards,pool_index_sha256='pool')
            args = (lambda p:json.loads(p.read_bytes()),sha)
            self.assertEqual(evidence(cfg,plan,*args),self.env)
            for altered in (dict(plan,pool_index_sha256='another'),dict(plan,shards=shards[::-1]),
                            dict(plan,batch_size=1)):
                with self.assertRaises(ValueError):
                    evidence(cfg,altered,*args)

            three = dict(plan, sharding_rule=REFINED_RULE,
                         shards=[dict(native_max_rank=r,adapter_ids=ids)
                                 for r,ids in refined_rank_partition(items,3)])
            new_cfg = dict(cfg,gpu_ids=[0,1,2],static_initialization=dict(
                cfg['static_initialization'],policy=REFINED_POLICY))
            self.assertEqual(evidence(new_cfg,three,*args),self.env)
            for bad_cfg,bad_plan in ((cfg,three),(new_cfg,plan),
                    (dict(new_cfg,gpu_ids=[0,0,1]),three),(dict(new_cfg,gpu_ids=[0,1]),three),
                    (new_cfg,dict(three,shards=three['shards'][::-1])),
                    (new_cfg,dict(three,shards=three['shards'][:2]+three['shards'][:1])),
                    (new_cfg,dict(three,pool_index_sha256='wrong')),
                    (dict(new_cfg,native_kernel_sha256='wrong'),three)):
                with self.subTest(bad_cfg=bad_cfg,bad_plan=bad_plan), self.assertRaises(ValueError):
                    evidence(bad_cfg,bad_plan,*args)

    def test_rank_refinement_uses_only_static_catalogue(self):
        items = [dict(id=f'r{rank}-{i:03}',native_max_rank=rank)
                 for rank,n in [(8,350),(16,150)] for i in range(n)]
        result = refined_rank_partition(items,3)
        self.assertEqual([(r,len(ids)) for r,ids in result],[(8,175),(8,175),(16,150)])
        self.assertEqual(result,refined_rank_partition(items[::-1],3))
        self.assertEqual(result[0][1],[row['id'] for row in items[:350:2]])
        self.assertEqual(result[1][1],[row['id'] for row in items[1:350:2]])
        self.assertEqual(result[2][1],[row['id'] for row in items[350:]])
        for catalog,devices in (([],3),(items,2),(items,501),(items,True),(items+[items[0]],3)):
            with self.assertRaises(ValueError):
                refined_rank_partition(catalog,devices)


if __name__ == '__main__':
    unittest.main()
