"""Synthetic in-memory contract tests. No GPU, evidence files or model results are produced."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from loquetier_static_budget import SINGLE_POLICY,SINGLE_RULE,batch_capacity,placement_rule,single_mixed_capacity


class MixedStatic(unittest.TestCase):
    def setUp(self):
        self.ids=['t%03d'%i for i in range(500)]
        ids=self.ids; self.k=Path('/example/one'); reg=Path('/example/registration')
        self.policy=dict(qualification_protocol=str(reg),qualification_protocol_sha256='reg',builder_sha256='builder')
        self.closed=dict(native_sha256='n',physical_release_sha256='l',physical_devices=1,native_two_token_forwards=500,
                         ready_ids=500,static_modules=112,performance_run=False)
        self.cfg=dict(gpu_ids=[0],native_kernel_sha256='kernel',native_args=dict(batch_size=4,context_tokens=1024))
        self.plan=dict(pool_index_sha256='pool',base_model='b',batch_size=4,context_tokens=1024,
            adapters=[dict(id=k,config_sha256=str(i%2),frozen_payload_sha256=str(i%2)) for i,k in enumerate(ids)],
            shards=[dict(native_max_rank=16,adapter_ids=ids.copy(),adapter_count=500,full_context_kv_bytes=88)])
        self.reg=dict(run='unit',model='b',logical_ids=ids,sources={'/example/native_init.py':'builder'},
            prepared_rank=16,pool_sha256='pool',native_kernel_sha256='kernel',representatives=ids[:2],prompt_request='req',greedy_tokens_per_id=2)
        self.n=dict(run='unit',registered_sha256='reg',ready_ids=500,matched_class_reference_ids=500,performance_run=False,modules=112,rank=16,
            native_tensor_fingerprints={'x':1},original_fingerprints={'x':1},prompt_request='req',original_tokens={ids[0]:[4,5],ids[1]:[4,6]},
            all_native_output_tokens={k:[4,5+i%2] for i,k in enumerate(ids)})
        self.end=dict(service_returncode=0,**{'pass':True,'native_gpu_context_release_confirmed':True,'service_path_removed':True})
        self.records={reg:self.reg,self.k/'native.json':self.n,self.k/'launch.json':self.end}
        self.hashes={reg:'reg',self.k/'native.json':'n',self.k/'launch.json':'l'}

    def score(self):
        return single_mixed_capacity(self.cfg,self.plan,self.policy,self.k/'closed.json',self.closed,self.records.__getitem__,self.hashes.__getitem__)

    def test_fixed_batch_no_seven_b_calibration(self):
        self.assertEqual(placement_rule({'policy':SINGLE_POLICY}),SINGLE_RULE)
        q=self.score(); self.assertIsNone(q['prompt_tokens'])
        self.assertEqual(batch_capacity(q,live=200,reserved=210,free=90,total=310)['batch'],4)
        with self.assertRaises(ValueError):batch_capacity(q,live=200,reserved=210,free=87,total=310)

    def test_none_or_partial_is_not_a_completed_qualification(self):
        self.n['all_native_output_tokens'][self.ids[-1]]=[0,0]
        with self.assertRaises(ValueError):self.score()
        self.n['all_native_output_tokens'][self.ids[-1]]=[4,6];self.end['native_gpu_context_release_confirmed']=False
        with self.assertRaises(ValueError):self.score()

    def test_cannot_import_another_shape_or_shard_proof(self):
        self.plan['shards'][0]['native_max_rank']=8
        with self.assertRaises(ValueError):self.score()
        self.plan['shards'][0]['native_max_rank']=16; self.plan['shards'][0]['adapter_ids'].reverse()
        with self.assertRaises(ValueError):self.score()


if __name__=='__main__':unittest.main()
