"""CFG must drop condition information in both VQ K/V and raw cross attention."""
import copy
import unittest
from unittest import mock

import torch

from model import JointModel
from vq_model import HEROModel
from test_v4_conditioning import bundle


torch.set_num_threads(2)


def small_model():
    torch.manual_seed(30)
    vq = HEROModel(dict(codebook_size=512, code_dim=32, latent_dim=32,
                       layers=2, heads=4, dropout=0., cond_dim=32,
                       text_vocab_size=10, audio_vocab_size=10))
    return JointModel(vq.model_args,
                      dict(state_mean=[0.] * 358, state_std=[1.] * 358),
                      history_frames=30, prediction_frames=60, diffusion_steps=10,
                      raw_cfg_scale=7.5, use_raw_ema=True, _vq=vq).eval().requires_grad_(False)


class CFGCacheTests(unittest.TestCase):
    def test_cfg_uses_true_null_kv_for_the_same_sampled_codes(self):
        net = small_model()
        cond = bundle([[1, 0, 0], [0, 0, 1]])
        frames = torch.tensor([9, 16])
        history = torch.randn(2, 30, 358)
        visits, prefix_visits = [], []
        def observe(module, args, kwargs):
            visits.append((int(args[1][0]), args[3]))
            prefix_visits.append(kwargs)
        handle = net.raw_ema.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            torch.manual_seed(823)
            with mock.patch.object(net.raw, 'forward', side_effect=AssertionError('Inference must use raw EMA')):
                result = net.generate(frames, cond, cfg_scale=1., raw_cfg_scale=2.,
                                      history=history, raw_seed=17)
        finally:
            handle.remove()

        self.assertEqual([t for t, _ in visits],
                         [t for t in range(9, -1, -1) for _ in range(2)])
        self.assertEqual(result['token_lengths'].tolist(), [3, 5])  # VQ plan contains F+1 frames.
        expected_positions = torch.arange(1, 17)[None].repeat(2, 1)
        expected_positions[0, 9:] = 0
        for kwargs in prefix_visits:
            torch.testing.assert_close(kwargs['history'], history, rtol=0, atol=0)
            self.assertTrue(torch.equal(kwargs['frame_positions'], expected_positions))
        conditional, actual_null = visits[0][1], visits[1][1]
        self.assertTrue(all(cache is conditional for _, cache in visits[::2]))
        self.assertTrue(all(cache is actual_null for _, cache in visits[1::2]))
        self.assertFalse(bool(actual_null['context']['active'].any()))
        for cache in (conditional, actual_null):
            self.assertTrue(torch.equal(cache['ids'], result['codes']))
            self.assertTrue(torch.equal(cache['lengths'], result['token_lengths']))

        null_context = net.vq.context(cond, torch.ones(len(frames), dtype=torch.bool))
        expected_null = net.cache_codes(result['codes'], result['token_lengths'], null_context)
        # Layer zero only sees code inputs; later layers have already consumed
        # condition attention, so copying conditional K/V is observably wrong.
        self.assertGreater(max(float((a - b).abs().max()) for a, b in
                               zip(conditional['kv'][1], expected_null['kv'][1])), 1e-4)
        for actual_layer, expected_layer in zip(actual_null['kv'], expected_null['kv']):
            for actual, expected in zip(actual_layer, expected_layer):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertFalse(actual.requires_grad)
        self.assertTrue(bool((result['raw_state'][0, frames[0]:] == 0).all()))

    def test_zero_cfg_is_condition_independent_when_sampled_codes_are_fixed(self):
        net = small_model()
        # A nonzero readout makes leaked condition information observable.
        net.raw_ema.output.weight.normal_(std=.02)
        cond = bundle([[1, 0, 0]])
        changed = copy.deepcopy(cond)
        changed.text_features = changed.text_features * -7 + 3
        changed.audio_features = changed.audio_features * 5 - 2
        frames = torch.tensor([9])
        history = torch.randn(1, 30, 358)
        fixed_codes = torch.tensor([[1, 2, 3]])

        def fixed_sample(lengths, condition, **kwargs):
            net.vq.last_routing = torch.zeros(len(lengths), 3)
            return fixed_codes.clone()

        with mock.patch.object(net.vq, 'generate', side_effect=fixed_sample):
            first = net.generate(frames, cond, cfg_scale=1., raw_cfg_scale=0., history=history, raw_seed=19)
            second = net.generate(frames, changed, cfg_scale=1., raw_cfg_scale=0., history=history, raw_seed=19)
        self.assertTrue(torch.equal(first['codes'], second['codes']))
        self.assertTrue(bool(torch.isfinite(first['raw_state']).all()))
        torch.testing.assert_close(first['raw_state'], second['raw_state'], rtol=0, atol=0)

    def test_cfg_cache_preserves_vq_rng_and_cfg_one_does_no_extra_work(self):
        net = small_model()
        net.raw_ema.output.weight.normal_(std=.02)
        reference = copy.deepcopy(net.vq)
        cond = bundle([[1, 0, 0], [0, 0, 1]])
        frames = torch.tensor([61, 64])  # Exercise two rolling segments.
        lengths = (frames + 1 + 3) // 4
        history = torch.randn(2, 30, 358)
        outputs = []
        for scale, expected_caches in ((1., 1), (2., 2), (None, 2)):
            with self.subTest(raw_cfg_scale=scale):
                torch.manual_seed(823)
                expected_codes = reference.generate(lengths, cond, cfg_scale=1.)
                expected_rng = torch.get_rng_state().clone()
                expected_routing = reference.last_routing.clone()
                torch.manual_seed(823)
                with mock.patch.object(net, 'cache_codes', wraps=net.cache_codes) as cache_spy, \
                     mock.patch.object(net.raw_ema, 'forward', wraps=net.raw_ema.forward) as raw_spy:
                    result = net.generate(frames, cond, cfg_scale=1., raw_cfg_scale=scale,
                                          history=history, raw_seed=23)
                self.assertEqual(cache_spy.call_count, expected_caches)
                self.assertEqual(raw_spy.call_count, 2 * 10 * expected_caches)
                self.assertTrue(torch.equal(result['codes'], expected_codes))
                self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                torch.testing.assert_close(result['modality_weights'], expected_routing,
                                           rtol=0, atol=0)
                self.assertEqual(result['raw_state'].shape, (2, 64, 358))
                self.assertTrue(bool((result['raw_state'][0, 61:] == 0).all()))
                outputs.append(result['raw_state'])
        self.assertFalse(torch.equal(outputs[0], outputs[1]))
        self.assertFalse(torch.equal(outputs[1], outputs[2]))


if __name__ == '__main__':
    unittest.main()
