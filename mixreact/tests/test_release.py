"""Exercise both release commands on temporary, non-research inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import common as C
from fit import prepare
from vendor.student import HAT
from vendor.state_vqvae import StateVQVAE


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        rng = np.random.default_rng(0)
        for name, shape in [('text', (77, 768)), ('audio', (1, 1024)), ('video', (16, 512)),
                            ('state', (64, 358)), ('history', (30, 358))]:
            np.save(self.root/(name+'.npy'), rng.normal(size=shape).astype('float32'))
        np.save(self.root/'tokens.npy', np.arange(16))
        self.row = dict(split='train', dataset='reactmotion', motion_id='one', state_path='state.npy',
                        target_tokens_path='tokens.npy', text_feature_path='text.npy', audio_feature_path='audio.npy')
        self.manifest = self.root/'train.jsonl'

    def test_train_resume_and_infer(self):
        video = dict(split='train', dataset='vimo', motion_id='two', state_path='state.npy',
                     target_tokens_path='tokens.npy', video_features_path='video.npy')
        self.manifest.write_text('\n'.join(map(json.dumps, [self.row, self.row, video])))
        def run(name, *args):
            subprocess.run(['bash', str(C.ROOT.parent/name), '--device', 'cpu', *args], cwd=self.root,
                           env=dict(os.environ, PYTHON=sys.executable), check=True)
        for _ in range(2):
            run('train.sh', '--manifest', 'train.jsonl', '--tiny', '--epochs', '1')
        saved = C.read_json(self.root/'runs/mixreact/config.json')
        self.assertFalse({'initial', 'vq', 'student', 'evaluator', 'eval_gpu'} & saved.keys())
        self.assertEqual(C.read_json(self.root/'runs/mixreact/inputs/normalization.json')['frames'], 128)
        hat = HAT(dim=32, layers=1, heads=4)
        torch.save(dict(model_args=hat.model_args(), model=hat.state_dict()), self.root/'hat.pt')
        run('infer.sh', '--checkpoint', 'runs/mixreact/training/last.pt', '--hat', 'hat.pt',
            '--history', 'history.npy', '--video-features', 'video.npy', '--frames', '61', '--output', 'result.npz')
        with np.load(self.root/'result.npz') as result:
            self.assertEqual(result['state358'].shape, (61, 358))
            self.assertEqual(result['first_action'].shape, (69,))
            self.assertTrue(np.isfinite(result['state358']).all())
        meta = C.read_json(self.root/'result.json')
        self.assertFalse(meta['raw_ema'])
        self.assertEqual(meta['raw_cfg_scale'], 2.5)

    def test_tokenizer_and_alignment(self):
        del self.row['target_tokens_path']
        self.manifest.write_text(json.dumps(self.row))
        args = dict(width=16, code_dim=16, depth=1)
        torch.save(dict(model=StateVQVAE(**args).state_dict(), args=args), self.root/'vq.pt')
        np.save(self.root/'mean.npy', np.zeros(358))
        np.save(self.root/'std.npy', np.ones(358))
        prepare(self.manifest, self.root/'cache', self.root/'vq.pt')
        self.assertEqual(np.load(self.root/'cache/000000.npy').shape, (16,))
        np.save(self.root/'tokens.npy', np.arange(15))
        self.manifest.write_text(json.dumps(dict(self.row, target_tokens_path='tokens.npy')))
        with self.assertRaisesRegex(ValueError, 'token IDs'):
            prepare(self.manifest, self.root/'other')
