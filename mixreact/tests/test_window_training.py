"""Exhaustive coverage, motion alignment, checkpoint cadence and exact resume."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import common as C
from configuration import defaults
from data import WholeMotionDataset
from model import JointModel
from training_loop import train
from window_data import WindowDataset, ExactBatchSampler, epoch_offset, window_collate
from test_joint import model as tiny_model
from test_v4_conditioning import bundle


class IndexedMotions:
    max_tokens = 128

    def __init__(self, lengths=(2, 36, 95)):
        self.rows = [dict(dataset='reactmotion', motion_id=str(i), group_id=str(i))
                     for i in range(len(lengths))]
        self.motions = {'reactmotion/'+str(i): dict(frames=n) for i,n in enumerate(lengths)}
        self.lengths = lengths

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        raw = np.broadcast_to((i*10000+np.arange(self.lengths[i],dtype=np.float32))[:,None],
                              (self.lengths[i],358)).copy()
        return dict(raw=raw, target=np.full((self.lengths[i]+3)//4,i,np.int64),
                    record=self.rows[i], motion_key='reactmotion/'+str(i))


class WindowCoverageTests(unittest.TestCase):
    def test_every_legal_anchor_once_per_cycle_without_global_rng_draws(self):
        source = IndexedMotions()
        data = WindowDataset(source)
        before = torch.get_rng_state().clone()
        expected = {(row,anchor) for row,n in enumerate(source.lengths) for anchor in range(n-1)}
        for cycle in range(2):
            seen = []
            offsets = []
            for epoch in range(1+30*cycle,31+30*cycle):
                data.set_epoch(epoch,117)
                offsets.append(data.offset)
                identities = [data.identity(i) for i in range(len(data))]
                self.assertTrue(all(anchor%30==data.offset for _,anchor in identities))
                seen.extend(identities)
            self.assertEqual(sorted(offsets),list(range(30)))
            self.assertEqual(set(seen),expected)
            self.assertEqual(len(seen),len(expected))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(epoch_offset(117,44),epoch_offset(117,44))

    def test_history_future_full_codes_and_conditions_keep_motion_identity(self):
        source = IndexedMotions()
        data = WindowDataset(source)
        epoch = next(e for e in range(1,31) if epoch_offset(10,e)==0)
        data.set_epoch(epoch,10)
        items = [data[i] for i in range(len(data))]
        for item in items:
            row = int(item['record']['motion_id']); anchor = item['window_anchor']
            raw = source[row]['raw']
            np.testing.assert_array_equal(item['target'],source[row]['target'])
            np.testing.assert_array_equal(item['history'],raw[np.maximum(np.arange(anchor-29,anchor+1),0)])
            np.testing.assert_array_equal(item['raw'],raw[anchor+1:anchor+61])
            self.assertEqual(item['history'][-1,0],row*10000+anchor)
            self.assertEqual(item['raw'][0,0],row*10000+anchor+1)
            self.assertEqual(item['sample_weight'],1.)
        with mock.patch('window_data.condition_bundle',side_effect=lambda rows, **kwargs:bundle([[1,0,0]]*len(rows))):
            batch = window_collate(items)
        for i,item in enumerate(items):
            count = len(item['raw'])
            self.assertEqual(int(batch['frame_lengths'][i]),count)
            self.assertTrue(bool((batch['raw'][i,count:]==0).all()))
            self.assertTrue(bool((batch['global_future_positions'][i,count:]==0).all()))
        self.assertEqual(data[-1]['sample_weight'],0.)

    def test_ddp_shards_cover_each_sample_once_including_uneven_empty_tail(self):
        for size in (1,2,3,5,6,7,13,32415,250845):
            for per_rank in (2,1024):
                shards = [list(ExactBatchSampler(size,per_rank,rank,3,811,4)) for rank in range(3)]
                self.assertEqual(len({len(x) for x in shards}),1)
                seen = [i for batches in shards for batch in batches for i in batch if i>=0]
                self.assertEqual(sorted(seen),list(range(size)))
                for step in range(len(shards[0])):
                    batches = [shards[r][step] for r in range(3)]
                    self.assertTrue(all(1<=len(b)<=per_rank for b in batches))
                    self.assertTrue(any(b!=[-1] for b in batches))


class WindowModelTests(unittest.TestCase):
    def test_preselected_window_is_normalized_once_and_never_resampled(self):
        base = tiny_model(.1)
        net = JointModel(base.vq.model_args,dict(state_mean=[2.]*358,state_std=[4.]*358),
                         raw_dropout=.1,_vq=base.vq).train()
        data = dict(target=torch.ones(2,25,dtype=torch.long),lengths=torch.tensor([25,25]),
                    raw=torch.full((2,5,358),10.),frame_lengths=torch.tensor([5,2]),
                    history=torch.full((2,30,358),6.),
                    global_future_positions=torch.tensor([[35,36,37,38,39],[88,89,0,0,0]]),
                    bundle=bundle([[1,0,0],[0,0,1]]))
        observed = []
        handle = net.raw.register_forward_pre_hook(lambda m,args,kwargs: observed.append(kwargs),with_kwargs=True)
        try:
            with mock.patch('rolling.sample_windows',side_effect=AssertionError('resampled anchor')):
                loss,_ = net.training_raw_loss(data,{},raw_seed=14)
        finally:
            handle.remove()
        self.assertAlmostEqual(float(loss),4.,places=6)  # zero head vs (10-2)/4
        torch.testing.assert_close(observed[0]['history'],torch.ones(2,30,358))
        self.assertTrue(torch.equal(observed[0]['frame_positions'],data['global_future_positions']))

    def test_activation_recomputation_preserves_outputs_gradients_and_rng(self):
        from test_joint import batch
        first = tiny_model(.2).train()
        with torch.no_grad():first.raw.output.weight.normal_(std=.02)
        second = copy.deepcopy(first)
        first.raw.gradient_checkpointing=False
        data=batch()
        context=first.vq.context(data['bundle'])
        before=torch.get_rng_state().clone()
        a,_=first.training_raw_loss(data,context,raw_seed=991);a.backward()
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        b,_=second.training_raw_loss(data,context,raw_seed=991);b.backward()
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for p,q in zip(first.raw.parameters(),second.raw.parameters()):
            torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in second.vq.parameters()))


class CheckpointResumeTests(unittest.TestCase):
    def test_ten_epoch_snapshots_are_immutable_and_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); data_dir=root/'data';data_dir.mkdir()
            rows=[];motions={}
            np.savez(data_dir/'text.npz',features=np.ones((77,768),np.float32))
            for i,frames in enumerate((36,65,95)):
                np.save(data_dir/('tokens%d.npy'%i),np.arange((frames+3)//4,dtype=np.int64))
                np.save(data_dir/('raw%d.npy'%i),np.full((frames,358),i+1,np.float32))
                rows.append(dict(dataset='reactmotion',motion_id=str(i),group_id=str(i),split='train',
                    target_tokens_path=str(data_dir/('tokens%d.npy'%i)),text_feature_path=str(data_dir/'text.npz')))
                motions['reactmotion/'+str(i)]=dict(file='raw%d.npy'%i,frames=frames,tokens=(frames+3)//4,
                                                  token_path=rows[-1]['target_tokens_path'])
            manifest=data_dir/'train.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            C.write_json(data_dir/'complete.json',dict(protocol='v19_original_v4_tokens_aligned_raw_v1',manifest_sha256=C.sha256(manifest)))
            C.write_json(data_dir/'motions.json',motions)
            C.write_json(data_dir/'normalization.json',dict(state_mean=[0.]*358,state_std=[1.]*358))
            base=tiny_model(.1)
            initial=JointModel(base.vq.model_args,dict(state_mean=[0.]*358,state_std=[1.]*358),raw_dropout=.1,_vq=base.vq)
            with mock.patch.dict(os.environ,{},clear=True):cfg=defaults()
            cfg.update(epochs=31,save_every=10,batch_size=4,raw_batch_size=4,train_gpus=[1],manifest=str(manifest),
                       data_dir=str(data_dir),fingerprint='window-resume-test',amp=False,num_workers=0)
            reference=root/'reference';reference.mkdir()
            resumed=root/'resumed';resumed.mkdir()
            def interrupt(message):
                if message.startswith('Epoch 20 saved'):raise InterruptedError('simulate termination after commit')
            with mock.patch('training_loop.JointModel.from_config',side_effect=lambda *args:copy.deepcopy(initial)):
                with mock.patch('training_loop.C.log'):
                    train(reference,cfg,0,1,torch.device('cpu'))
                with mock.patch('training_loop.C.log',side_effect=interrupt):
                    with self.assertRaises(InterruptedError):train(resumed,cfg,0,1,torch.device('cpu'))
                digest=C.sha256(resumed/'training/epoch_0010.pt')
                with mock.patch('training_loop.C.log'):
                    train(resumed,cfg,0,1,torch.device('cpu'))
            self.assertEqual(C.sha256(resumed/'training/epoch_0010.pt'),digest)
            self.assertEqual(sorted(p.name for p in (resumed/'training').glob('epoch_*.pt')),
                             ['epoch_0010.pt','epoch_0020.pt','epoch_0030.pt','epoch_0031.pt'])
            a=torch.load(reference/'training/last.pt',map_location='cpu',weights_only=False)
            b=torch.load(resumed/'training/last.pt',map_location='cpu',weights_only=False)
            self.assertEqual((b['epoch'],b['world_size']),(31,1))
            self.assertEqual(a['raw_step'],b['raw_step'])
            for key,value in a['model'].items():
                torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0,msg=key)
            torch.testing.assert_close(a['rng']['torch'],b['rng']['torch'],rtol=0,atol=0)
            self.assertTrue((resumed/'training_done.json').exists())


if __name__=='__main__':unittest.main()
