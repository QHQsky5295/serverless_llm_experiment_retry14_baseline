import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ieee_tc_slora_gqa_serving_witness as witness
import prepare_tc_slora_gqa_probe_service as builder


class Tensor:
    """Interface-only checks: no model invocation and not a CUDA result."""
    is_cuda=True
    def __init__(self,shape):self.shape=shape
    def data_ptr(self):return id(self)
    def numel(self):return self.shape[0]


class TestInvocation(unittest.TestCase):
    def setUp(self):
        pool=NS(key_buffer=[Tensor((25,8,128))],value_buffer=[Tensor((25,8,128))])
        m=NS(mem_manager=pool,a_start=object(),a_len=object(),a_loc=object(),a_scaling=object())
        self.e=NS(infer_adapter=m,max_lora_dim=16,req_bins=Tensor((1,)),batch_req_bins=Tensor((9,)))

    def call(self,stage,i):
        e=self.e;m=e.infer_adapter;p=i//2;up=i%2
        bins=e.req_bins if stage=='decode' else e.batch_req_bins
        x,y=(16,(3072,1024,1024,3072)[p]) if up else (3072,16)
        w=(m.mem_manager.value_buffer if up else m.mem_manager.key_buffer)[0]
        return [Tensor((bins.numel(),y)),Tensor((bins.numel(),x)),w,m.a_start,m.a_len,m.a_loc,bins,p,m.a_scaling]

    def test_both_phases_and_eight_calls(self):
        for phase in ('prefill','decode'):
            for i in range(8):
                c=witness.projection(self.e,phase,i,self.call(phase,i))
                self.assertEqual(c['projection'],'qkvo'[i//2])
                self.assertEqual(c['direction'],'expand' if i%2 else 'shrink')

    def test_substitution_and_phase_rejected(self):
        for j in (2,3,4,5,6,7,8):
            args=self.call('prefill',1);args[j]=Tensor((25,8,128)) if j==2 else 2 if j==7 else object()
            with self.assertRaises(ValueError):witness.projection(self.e,'prefill',1,args)
        with self.assertRaises(ValueError):witness.projection(self.e,'decode',2,self.call('prefill',2))
        args=self.call('decode',3);args[0]=Tensor((1,3072))
        with self.assertRaises(ValueError):witness.projection(self.e,'decode',3,args)

    def test_source_markers_are_exclusive(self):
        for src in ('none','same same'):
            with self.assertRaises(ValueError):builder.once(src,'same','new')

if __name__=='__main__':
    unittest.main()
