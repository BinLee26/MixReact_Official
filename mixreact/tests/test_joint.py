"""VQ equivalence, RNG/gradient isolation, shared motion and DDPM numerics."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import torch
from torch.nn import functional as F
import common as C
from diffusion import DDPM
from model import JointModel, RawBlock, observe_vq, PROTOCOL, load_model
from vq_model import HEROModel
from train import make_optimizers, update, rng_state, restore_rng
from configuration import defaults
from test_v4_conditioning import bundle

torch.set_num_threads(2)


def model(dropout=0.):
    torch.manual_seed(30)
    vq=HEROModel(dict(codebook_size=512,code_dim=32,latent_dim=32,layers=2,heads=4,
        dropout=dropout,cond_dim=32,text_vocab_size=10,audio_vocab_size=10))
    return JointModel(vq.model_args,dict(state_mean=[0.]*358,state_std=[1.]*358),raw_dropout=dropout,
                      history_frames=0, use_raw_ema=False, _vq=vq)


def batch():
    return dict(target=torch.tensor([[1,1,1],[30,30,30],[100,101,102]]),lengths=torch.tensor([3,3,3]),
                raw=torch.randn(3,13,358),frame_lengths=torch.tensor([13,12,13]),
                bundle=bundle([[1,0,0],[0,1,0],[0,0,1]]),eligible=~torch.eye(3,dtype=torch.bool),
                dataset=torch.tensor([0,0,1]))


class ExactVQTests(unittest.TestCase):
    def test_no_router_parameters_and_original_hero_vendor_is_preserved(self):
        net = model()
        forbidden = ('router', 'anchor_head', 'quality_head', 'pair_head', 'slot_')
        self.assertFalse(any(any(word in name for word in forbidden)
                             for name, _ in net.named_parameters()))
        self.assertTrue(hasattr(net.vq.base, 'condition'))
        self.assertFalse(hasattr(net.raw, 'condition'))
        original = C.ROOT.parent / 'v4'
        for source in (original/'vendor/hero').rglob('*.py'):
            self.assertEqual(source.read_bytes(), (C.ROOT/'vendor/hero'/source.relative_to(original/'vendor/hero')).read_bytes())

    def test_both_experts_read_the_same_encoded_condition_memory(self):
        net = model().eval(); data = batch()
        context = net.vq.context(data['bundle'])
        seen = []
        handles = [block.cross_attn.register_forward_pre_hook(
            lambda module, args: seen.append(args[1]))
            for block in [*net.vq.base.blocks, *net.raw.blocks]]
        try:
            cache = net.cache_codes(data['target'], data['lengths'], context)
            net.raw(torch.randn_like(data['raw']), torch.tensor([0,1,2]),
                    data['frame_lengths'], cache)
        finally:
            for handle in handles: handle.remove()
        self.assertEqual(len(seen), 4)
        for memory in seen:
            torch.testing.assert_close(memory, context['memory'], rtol=0, atol=0)
            self.assertEqual(memory.data_ptr(), context['memory'].data_ptr())
        # VQ owns the differentiable encoder; raw shares its storage through a
        # detached view instead of introducing a second condition encoder.
        self.assertTrue(all(memory.requires_grad for memory in seen[:2]))
        self.assertTrue(all(not memory.requires_grad for memory in seen[2:]))

    def test_observing_vq_does_not_change_forward_or_rng(self):
        net=model(.2).train(); data=batch(); context=net.vq.context(data['bundle'])
        start=torch.get_rng_state(); reference=net.vq(data['target'],data['lengths'],context)
        expected=torch.get_rng_state(); torch.set_rng_state(start)
        with observe_vq(net.vq) as cache:
            actual=net.vq(data['target'],data['lengths'],context)
        torch.testing.assert_close(reference,actual,rtol=0,atol=0)
        self.assertTrue(torch.equal(expected,torch.get_rng_state()))
        self.assertEqual(len(cache['kv']),2)
        self.assertTrue(all(not t.requires_grad for kv in cache['kv'] for t in kv))
        self.assertFalse(any(module._forward_pre_hooks for module in net.vq.modules()))

    def test_raw_sampling_preserves_standalone_vq_codes_and_rng(self):
        net=model().eval(); cond=bundle([[1,0,0],[0,0,1]]); frames=torch.tensor([9,16]); lengths=(frames+3)//4
        reference=copy.deepcopy(net.vq).eval()
        torch.manual_seed(823); expected=reference.generate(lengths,cond,steps=8); expected_rng=torch.get_rng_state()
        torch.manual_seed(823); result=net.generate(frames,cond,steps=8)
        self.assertTrue(torch.equal(expected,result['codes']))
        self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))
        self.assertEqual(result['raw_state'].shape,(2,16,358))
        self.assertTrue(bool((result['raw_state'][0,9:]==0).all()))
        with torch.no_grad():
            for parameter in net.raw.parameters(): parameter.add_(torch.randn_like(parameter)*.001)
        torch.manual_seed(823); other=net.generate(frames,cond,steps=8,raw_seed=999)
        self.assertTrue(torch.equal(expected,other['codes']))
        self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))

    def test_raw_updates_preserve_standalone_vq_training_and_rng(self):
        net=model(.2).train(); reference=copy.deepcopy(net.vq).train(); data=batch()
        cfg=defaults(True); cfg.update(amp=False,learning_rate=1e-3,raw_lr=.002)
        joint_opts=make_optimizers(net,cfg)
        reference_opt=torch.optim.AdamW(reference.parameter_groups(cfg['learning_rate']),weight_decay=.01)
        for step in range(3):
            before=torch.get_rng_state()
            reference_opt.zero_grad(set_to_none=True)
            expected,_=reference.loss(data['target'],data['lengths'],data['bundle'],data['eligible'],data['dataset'])
            expected.backward(); reference_opt.step()
            expected_rng=torch.get_rng_state(); torch.set_rng_state(before)
            actual=update(net,data,joint_opts,cfg,step,torch.device('cpu'))
            self.assertEqual(float(expected),actual['vq_loss'])
            self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))
            for key,value in reference.state_dict().items():
                torch.testing.assert_close(value,net.vq.state_dict()[key],rtol=0,atol=0,msg=key)
        self.assertGreater(float(net.raw.input.weight.grad.norm()),0.)

    def test_raw_loss_has_no_vq_gradients_and_does_read_vq(self):
        net=model().train(); data=batch()
        with torch.no_grad(): net.raw.output.weight.normal_(std=.02)
        _,loss,_=net.training_losses(data,33); loss.backward()
        self.assertTrue(all(p.grad is None for p in net.vq.parameters()))
        self.assertGreater(float(net.raw.input.weight.grad.norm()),0.)
        context=net.vq.context(data['bundle'])
        first=net.cache_codes(data['target'],data['lengths'],context)
        second=net.cache_codes((data['target']+17)%512,data['lengths'],context)
        noisy=torch.randn(3,13,358); t=torch.tensor([0,23,49])
        a=net.raw(noisy,t,data['frame_lengths'],first); b=net.raw(noisy,t,data['frame_lengths'],second)
        self.assertGreater(float((a-b).abs().max()),1e-6)

    def test_generation_visits_exactly_all_50_reverse_steps(self):
        net=model().eval(); seen=[]
        handle=net.raw.register_forward_pre_hook(lambda module,args: seen.append(args[1].clone()))
        try: net.generate(torch.tensor([7]),bundle([[1,0,0]]),steps=8)
        finally: handle.remove()
        self.assertEqual([int(x[0]) for x in seen],list(range(net.diffusion.steps-1,-1,-1)))
        with self.assertRaisesRegex(ValueError,'empty history'):
            net.generate(torch.tensor([7]),bundle([[1,0,0]]),history=torch.zeros(1,16,358))

    def test_checkpoint_and_rng_roundtrip(self):
        base=model()
        net=JointModel(base.vq.model_args,base.model_args['normalization'],_vq=base.vq).eval()
        with torch.no_grad(): net.raw_ema.output.weight.normal_(std=.01)
        cond=bundle([[1,0,0]]); history=torch.randn(1,30,358); state=rng_state()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            torch.save(dict(model_version=19,protocol=PROTOCOL,model=net.state_dict(),model_args=net.model_args),path)
            restored,_=load_model(path)
            restored.eval(); restore_rng(state); a=net.generate(torch.tensor([9]),cond,history=history)
            restore_rng(state); b=restored.generate(torch.tensor([9]),cond,history=history)
            torch.testing.assert_close(a['raw_state'],b['raw_state'],rtol=0,atol=0)
            self.assertTrue(torch.equal(a['codes'],b['codes']))
            torch.save(dict(model_version=4),path)
            with self.assertRaisesRegex(ValueError,'v19'): load_model(path)


class JointAttentionTests(unittest.TestCase):
    def test_single_softmax_across_vq_and_raw_and_detached_vq(self):
        layer=RawBlock(8,2,0.).eval()
        with torch.no_grad():
            layer.qkv.weight.zero_(); layer.qkv.bias.zero_(); layer.qkv.bias[16:].fill_(1.)
            layer.joint_output.weight.copy_(torch.eye(8)); layer.joint_output.bias.zero_()
        x=torch.zeros(1,3,8); vq_k=torch.zeros(1,2,2,4,requires_grad=True)
        vq_v=torch.full((1,2,2,4),2.,requires_grad=True)
        out=layer.joint(x,torch.zeros(1,8),torch.ones(1,3,dtype=torch.bool),
                        (vq_k,vq_v),torch.ones(1,2,dtype=torch.bool))
        torch.testing.assert_close(out,torch.full_like(out,7/5))
        out.sum().backward()
        self.assertIsNone(vq_k.grad); self.assertIsNone(vq_v.grad)
        self.assertIsNotNone(layer.qkv.bias.grad)

    def test_masked_vq_keys_cannot_change_raw(self):
        layer=RawBlock(8,2,0.).eval(); x=torch.randn(1,3,8); time=torch.randn(1,8)
        valid=torch.tensor([[True,True,False]]); vv=torch.tensor([[True,False]])
        k,v=torch.randn(1,2,2,4),torch.randn(1,2,2,4)
        a=layer.joint(x,time,valid,(k,v),vv)
        k[:,:,1]=10000; v[:,:,1]=-10000
        b=layer.joint(x,time,valid,(k,v),vv)
        torch.testing.assert_close(a,b,rtol=0,atol=0)


class DDPMTests(unittest.TestCase):
    def test_all_forward_steps_and_analytic_posterior(self):
        for steps in (10,50):
            with self.subTest(steps=steps):
                ddpm=DDPM(steps); clean=torch.randn(steps,3,358); noise=torch.randn_like(clean); t=torch.arange(steps)
                noisy=ddpm.q_sample(clean,t,noise)
                mean,var=ddpm.posterior(noisy,t,predicted_clean=clean)
                expected=(noisy-ddpm.beta[t,None,None]/(1-ddpm.alpha_bar[t,None,None]).sqrt()*noise)/ddpm.alpha[t,None,None].sqrt()
                torch.testing.assert_close(mean,expected,rtol=1e-3,atol=8e-4)
                torch.testing.assert_close(mean[0],clean[0],rtol=2e-5,atol=2e-5)
                self.assertEqual(float(var[0]),0.); self.assertTrue(bool((var[1:]>0).all()))
                a=ddpm.reverse_step(noisy,t,predicted_clean=clean,noise=torch.randn_like(noisy))
                b=ddpm.reverse_step(noisy,t,predicted_clean=clean,noise=torch.randn_like(noisy))
                torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
                self.assertGreater(float((a[1:]-b[1:]).abs().max()),0.)
        with self.assertRaisesRegex(ValueError,'10.*50'): DDPM(1000)
