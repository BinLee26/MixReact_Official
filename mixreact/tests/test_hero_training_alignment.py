"""Numerical parity with method_hero's original masked-token trainer."""
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import torch
from configuration import defaults,validate
from train import make_optimizers
from vq_model import HEROModel
from test_v4_conditioning import bundle


class HEROTrainingAlignmentTests(unittest.TestCase):
    def test_mask_loss_gradients_adam_and_rng_match_original_hero(self):
        torch.manual_seed(981)
        net=HEROModel(dict(codebook_size=512,code_dim=32,latent_dim=32,layers=2,heads=4,
                          dropout=.2,cond_dim=32,text_vocab_size=10,audio_vocab_size=10)).train()
        reference=copy.deepcopy(net.base).train()
        cond=bundle([[1,0,0],[0,1,0],[0,0,1]])
        ids=torch.randint(512,(3,13));lengths=torch.full((3,),13,dtype=torch.long)
        with mock.patch.dict(os.environ,{},clear=True):cfg=defaults()
        optimizer,_=make_optimizers(SimpleNamespace(vq=net,raw=torch.nn.Linear(1,1)),cfg)
        ref_optimizer=torch.optim.AdamW([p for p in reference.parameters() if p.requires_grad],
                                       lr=2e-4,weight_decay=.01)
        for _ in range(3):
            before=torch.get_rng_state().clone()
            ref_optimizer.zero_grad(set_to_none=True)
            expected=reference.loss(ids,lengths,cond,mask_prob=.5)
            expected.backward();ref_optimizer.step()
            after=torch.get_rng_state().clone();torch.set_rng_state(before)
            optimizer.zero_grad(set_to_none=True)
            actual,_=net.loss(ids,lengths,cond,dataset=torch.tensor([0,0,1]))
            actual.backward();optimizer.step()
            self.assertTrue(torch.equal(after,torch.get_rng_state()))
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
            for (name,p),(other,q) in zip(net.base.named_parameters(),reference.named_parameters()):
                self.assertEqual(name,other)
                torch.testing.assert_close(p,q,rtol=1e-5,atol=2e-6,msg=name)
                if p.grad is not None:
                    torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=2e-6,msg=name)
                    torch.testing.assert_close(optimizer.state[p]['exp_avg'],
                                               ref_optimizer.state[q]['exp_avg'],rtol=1e-4,atol=2e-7)

    def test_mask_draws_match_hero_including_empty_row_fallback(self):
        torch.manual_seed(35)
        net=HEROModel(dict(codebook_size=512,code_dim=32,latent_dim=32,layers=1,heads=4,
                          dropout=0.,cond_dim=32,text_vocab_size=10,audio_vocab_size=10)).train()
        cond=bundle([[1,0,0]]*64)
        ids=torch.zeros(64,9,dtype=torch.long);lengths=torch.arange(64)%9+1
        before=torch.get_rng_state().clone()
        valid=torch.arange(9)[None]<lengths[:,None]
        expected=(torch.rand_like(ids.float())<.5)&valid
        for row in range(len(expected)):
            if not bool(expected[row].any()):expected[row,0]=True
        torch.set_rng_state(before)
        captured=[]
        hook=net.register_forward_pre_hook(lambda module,args:captured.append(args[0].clone()))
        try:net.loss(ids,lengths,cond)
        finally:hook.remove()
        torch.testing.assert_close(captured[0].eq(512),expected,rtol=0,atol=0)
        self.assertTrue(bool((~expected[:,0]).any()))

    def test_from_scratch_uses_architecture_without_loading_checkpoint_weights(self):
        args=dict(codebook_size=512,code_dim=32,latent_dim=32,layers=1,heads=4,
                  dropout=.2,cond_dim=32,text_vocab_size=10,audio_vocab_size=10)
        net=HEROModel(args)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'hero.pt'
            torch.save(dict(model=net.base.state_dict(),args={}),path)
            with mock.patch('vq_model.infer_obs_token_config',return_value=args), \
                 mock.patch('vq_model.load_obs_token_state_dict',side_effect=AssertionError('pretrained weights loaded')):
                fresh=HEROModel.from_base(path,pretrained=False)
            self.assertFalse(torch.equal(net.base.output.weight,fresh.base.output.weight))
            self.assertEqual(fresh.cond_drop_prob,0.)

    def test_old_finetuning_flags_are_rejected(self):
        for name,value in [('BACKBONE_LR','1e-5'),('WARMUP_EPOCHS','5')]:
            with mock.patch.dict(os.environ,{name:value},clear=True):
                with self.assertRaisesRegex(ValueError,'one constant LR'):defaults()
        for field,value in [('amp',True),('pretrained',True),('cond_drop_prob',.1),
                            ('vq_loss_reduction','dataset_balanced'),('vq_grad_clip',1.)]:
            with mock.patch.dict(os.environ,{},clear=True):cfg=defaults()
            cfg[field]=value
            with self.assertRaises(ValueError):validate(cfg)


if __name__=='__main__':unittest.main()
