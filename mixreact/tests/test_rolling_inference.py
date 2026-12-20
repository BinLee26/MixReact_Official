"""CPU-only rolling-reference identity, feedback, timing and CLI contracts."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

import infer
from controller import RollingReferences, select_plan_rows


def prepared(keys, counts, identities):
    ids = torch.tensor([identities[key] for key in keys], dtype=torch.long)
    cache = dict(ids=ids[:, None].clone(), lengths=torch.ones(len(keys), dtype=torch.long),
                 kv=[(ids[:, None, None, None].float(), ids[:, None, None, None].float()+10)],
                 context=dict(memory=[ids[:, None, None].float()], active=torch.ones(len(keys), 3)))
    return dict(codes=ids[:, None], token_lengths=torch.ones(len(keys), dtype=torch.long),
                cache=cache, null_cache=cache,
                frame_lengths=torch.tensor([counts[key]+1 for key in keys]), raw_cfg_scale=7.5)


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate_segment(self, plan, frame_lengths, history, frame_offsets, raw_seed):
        ids = plan['codes'][:, 0]
        torch.testing.assert_close(ids, plan['cache']['ids'][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(ids.float(), plan['cache']['kv'][0][0][:, 0, 0, 0], rtol=0, atol=0)
        torch.testing.assert_close(ids, plan['null_cache']['ids'][:, 0], rtol=0, atol=0)
        self.calls.append(dict(ids=ids.clone(), lengths=frame_lengths.clone(),
                               history=history.clone(), offsets=frame_offsets.clone(), seed=raw_seed))
        future_index = frame_offsets[:, None]+torch.arange(int(frame_lengths.max()))[None]
        raw = (ids[:, None]*10000+future_index).float()[:, :, None].expand(-1, -1, 358).clone()
        valid = torch.arange(raw.shape[1])[None] < frame_lengths[:, None]
        return dict(raw_state=raw.masked_fill(~valid[:, :, None], 0.))


class RollingInferenceTests(unittest.TestCase):
    def setup_case(self):
        counts = dict(short=7, long=125, middle=61)
        ids = dict(short=1, long=2, middle=3)
        # VQ sampling order differs from simulator order, and spans two batches.
        batches = [(keys, prepared(keys, counts, ids)) for keys in (['short', 'long'], ['middle'])]
        keys = ['long', 'middle', 'short']
        current = torch.tensor([ids[key]*100 for key in keys]).float()[:, None].expand(-1, 358).clone()
        generator = FakeGenerator()
        manager = RollingReferences(generator, batches, keys, counts, current, sampling_seed=10107)
        return manager, generator, keys, counts, ids, current

    def test_actual_feedback_replanning_identity_and_complete_reference_artifacts(self):
        manager, generator, keys, counts, ids, initial = self.setup_case()
        for step in range(125):
            active = [step < counts[key] for key in keys]
            self.assertEqual(manager.active.tolist(), active)
            target = manager.targets()
            self.assertEqual(manager.history[:, -16:].shape, (3, 16, 358))
            for index, key in enumerate(keys):
                if active[index]:
                    self.assertEqual(float(target[index, 0]), ids[key]*10000+step+1)
                else:
                    self.assertEqual(float(target[index, 0]), float(manager.history[index, -1, 0]))
            # Actual simulator response deliberately differs from the target.
            manager.observe(initial+step+1)
        result = manager.completed_references()
        for index, key in enumerate(keys):
            self.assertEqual(result[key].shape, (counts[key]+1, 358))
            torch.testing.assert_close(result[key][0], initial[index])
            expected = ids[key]*10000+torch.arange(1, counts[key]+1)
            torch.testing.assert_close(result[key][1:, 0], expected.float(), rtol=0, atol=0)
        self.assertFalse(bool(manager.active.any()))
        self.assertEqual(manager.replanning_calls, 5)
        self.assertEqual([call['ids'].tolist() for call in generator.calls], [[1, 2], [3], [2], [3], [2]])
        self.assertEqual([call['lengths'].tolist() for call in generator.calls], [[7, 60], [60], [60], [1], [5]])
        self.assertEqual([call['offsets'].tolist() for call in generator.calls], [[1, 1], [1], [61], [61], [121]])
        self.assertEqual(len({call['seed'] for call in generator.calls}), 5)
        # First history repeats the actual initial state. Second/third windows
        # contain the latest 30 actual responses, never the generated targets.
        for call in generator.calls:
            start = int(call['offsets'][0])-1
            for row, identity in enumerate(call['ids'].tolist()):
                expected = (torch.full((30,), identity*100) if start == 0
                            else identity*100+torch.arange(start-29, start+1)).float()
                torch.testing.assert_close(call['history'][row, :, 0], expected, rtol=0, atol=0)

    def test_target_observation_order_and_unfinished_save_are_rejected(self):
        manager, _, _, _, _, current = self.setup_case()
        with self.assertRaisesRegex(RuntimeError, 'must follow'):
            manager.observe(current)
        with self.assertRaisesRegex(RuntimeError, 'unfinished'):
            manager.completed_references()
        manager.targets()
        with self.assertRaisesRegex(RuntimeError, 'actual post-action'):
            manager.targets()
        manager.observe(current+1)
        manager.targets()
        with self.assertRaisesRegex(ValueError, 'Nonfinite actual'):
            manager.observe(torch.full_like(current, float('nan')))

    def test_subsetting_prepared_cache_preserves_identities_and_original(self):
        counts = dict(a=10, b=20, c=30)
        plan = prepared(['a', 'b', 'c'], counts, dict(a=7, b=11, c=13))
        selected = select_plan_rows(plan, torch.tensor([2, 0]))
        self.assertEqual(selected['codes'][:, 0].tolist(), [13, 7])
        self.assertEqual(selected['frame_lengths'].tolist(), [31, 11])
        self.assertEqual(selected['cache']['kv'][0][1][:, 0, 0, 0].tolist(), [23., 17.])
        self.assertEqual(selected['raw_cfg_scale'], 7.5)
        selected['codes'][0, 0] = 999
        self.assertEqual(plan['codes'][:, 0].tolist(), [7, 11, 13])

    def test_wrong_plan_lengths_and_invalid_model_output_fail(self):
        counts = dict(a=2)
        plan = prepared(['a'], counts, dict(a=1))
        plan['frame_lengths'][0] = 2
        with self.assertRaisesRegex(ValueError, r'T\+1'):
            RollingReferences(FakeGenerator(), [(['a'], plan)], ['a'], counts, torch.zeros(1, 358), 1)
        manager, generator, _, _, _, _ = self.setup_case()
        with mock.patch.object(generator, 'generate_segment', return_value=dict(raw_state=torch.zeros(1, 1, 358))):
            with self.assertRaisesRegex(ValueError, 'Invalid generated rolling'):
                manager.targets()


class HistoryCLIInferenceTests(unittest.TestCase):
    def test_load_history_requires_finite_physical_float_array(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.npy'
            expected = np.arange(30*358, dtype=np.float32).reshape(30, 358)
            np.save(path, expected)
            torch.testing.assert_close(infer.load_history(path, 'cpu'), torch.from_numpy(expected)[None])
            for invalid in (np.zeros((16, 358), np.float32), np.zeros((30, 358), np.int64),
                            np.full((30, 358), np.nan, np.float32)):
                np.save(path, invalid)
                with self.assertRaisesRegex(ValueError, 'finite floating State358'):
                    infer.load_history(path, 'cpu')

    def test_cli_requires_observed_history(self):
        with mock.patch('sys.argv', ['infer.py', '--checkpoint', 'unused', '--frames', '10', '--output', 'unused']), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                infer.main()
        self.assertEqual(error.exception.code, 2)

    def test_cli_marks_predicted_history_continuation_as_offline(self):
        class FakeModel:
            raw_prediction_type = 'x0'
            history_frames, prediction_frames, use_raw_ema = 30, 60, True
            diffusion = types.SimpleNamespace(steps=10)
            vq = types.SimpleNamespace(context=lambda bundle: dict(agreement=torch.ones(1, 3, 3),
                                                                  active=torch.tensor([[True, False, False]])))
            def eval(self): return self
            def requires_grad_(self, value): return self
            def generate(self, lengths, bundle, **kwargs):
                self.kwargs = kwargs
                self.lengths = lengths
                return dict(raw_state=torch.full((1, int(lengths[0]), 358), 3.),
                            codes=torch.tensor([[1, 2]]), modality_weights=torch.tensor([[1., 0., 0.]]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history, checkpoint, output = root/'history.npy', root/'model.pt', root/'result.npz'
            np.save(history, np.ones((30, 358), dtype=np.float32))
            checkpoint.write_bytes(b'fake checkpoint identity')
            model = FakeModel()
            args = ['infer.py', '--checkpoint', str(checkpoint), '--history', str(history),
                    '--frames', '65', '--output', str(output), '--device', 'cpu', '--text-features', 'text.npz']
            with mock.patch('sys.argv', args), mock.patch.object(infer, 'condition_bundle', return_value=__import__('types').SimpleNamespace(modality_mask=torch.tensor([[True, False, False]]))), \
                 mock.patch.object(infer, 'move_bundle', side_effect=lambda bundle, device: bundle), \
                 mock.patch.object(infer, 'load_model', return_value=(model, dict(protocol='test', epoch=1))):
                infer.main()
            self.assertEqual(model.lengths.tolist(), [65])
            self.assertEqual(model.kwargs['history'].shape, (1, 30, 358))
            self.assertEqual(model.kwargs['raw_cfg_scale'], 7.5)
            metadata = json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(metadata['ddpm_steps'], 10)
            self.assertEqual(metadata['history_frames'], 30)
            self.assertIn('offline', metadata['sampling_mode'])
            self.assertIn('generated states', metadata['history_update'])
            with np.load(output) as saved:
                self.assertEqual(saved['state358'].shape, (65, 358))
                self.assertEqual(float(saved['state358'][0, 0]), 3.)


class RealModelRollingInferenceTests(unittest.TestCase):
    def small_model(self):
        from model import JointModel
        from vq_model import HEROModel
        torch.set_num_threads(2)
        torch.manual_seed(1907)
        vq = HEROModel(dict(codebook_size=512, code_dim=32, latent_dim=32, layers=2, heads=4,
            dropout=0., cond_dim=32, text_vocab_size=10, audio_vocab_size=10))
        return JointModel(vq.model_args, dict(state_mean=[2.]*358, state_std=[3.]*358),
                          history_frames=30, prediction_frames=60, diffusion_steps=10,
                          use_raw_ema=True, _vq=vq).eval().requires_grad_(False)

    def test_real_plan_sampler_normalization_ema_and_observed_history_across_boundary(self):
        from test_v4_conditioning import bundle
        net = self.small_model()
        plan = net.prepare_plan(torch.tensor([66, 3]), bundle([[1, 0, 0], [1, 0, 0]]),
                                steps=2, raw_cfg_scale=7.5)
        counts, keys = dict(long=65, short=2), ['short', 'long']
        initial = torch.tensor([5., 2.])[:, None].expand(-1, 358).clone()
        manager = RollingReferences(net, [(['long', 'short'], plan)], keys, counts, initial, 17)
        calls = []
        def predicted_clean(state, times, lengths, cache, *, history, frame_positions):
            calls.append(dict(times=times.clone(), history=history.clone(), positions=frame_positions.clone()))
            return history[:, -1:, :].expand_as(state)+frame_positions[:, :, None]/100
        rng_before = torch.get_rng_state().clone()
        with mock.patch.object(net.raw_ema, 'forward', side_effect=predicted_clean), \
             mock.patch.object(net.raw, 'forward', side_effect=AssertionError('Rolling inference must use raw EMA')), \
             mock.patch.object(net.vq, 'forward', side_effect=AssertionError('VQ must remain cached during raw replanning')):
            for step in range(65):
                target = manager.targets()
                start = (step//60)*60
                for row, key in enumerate(keys):
                    if step < counts[key]:
                        expected = initial[row]+start*.1+(step+1)*.03
                        torch.testing.assert_close(target[row], expected, rtol=2e-6, atol=2e-6)
                manager.observe(initial+(step+1)*.1)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertEqual(len(calls), 40)  # 2 segments x 10 native steps x conditional/unconditional.
        self.assertEqual([int(call['times'][0]) for call in calls[:20]],
                         [step for step in range(9, -1, -1) for _ in range(2)])
        self.assertEqual(calls[0]['positions'][0].tolist(), list(range(1, 61)))
        self.assertEqual(calls[20]['positions'][0].tolist(), list(range(61, 66)))
        torch.testing.assert_close(calls[0]['history'][:, -1, 0], torch.tensor([0., 1.]))
        expected_history = torch.arange(31, 61).float()*.1/3
        torch.testing.assert_close(calls[20]['history'][0, :, 0], expected_history)
        references = manager.completed_references()
        self.assertEqual(references['long'].shape, (66, 358))
        self.assertEqual(references['short'].shape, (3, 358))

    def test_actual_raw_history_attention_changes_a_real_segment(self):
        from test_v4_conditioning import bundle
        net = self.small_model()
        with torch.no_grad():
            net.raw_ema.output.weight.normal_(std=.02)
        plan = net.prepare_plan(torch.tensor([5]), bundle([[1, 0, 0]]), steps=2, raw_cfg_scale=1.)
        history = torch.full((1, 30, 358), 2.)
        kwargs = dict(frame_lengths=torch.tensor([4]), frame_offsets=torch.tensor([1]), raw_seed=19,
                      initial_noise=torch.zeros(1, 4, 358))
        first = net.generate_segment(plan, history=history, **kwargs)['raw_state']
        second = net.generate_segment(plan, history=history+1, **kwargs)['raw_state']
        self.assertEqual(first.shape, (1, 4, 358))
        self.assertTrue(bool(torch.isfinite(first).all() and torch.isfinite(second).all()))
        self.assertGreater(float((first-second).abs().max()), 1e-5)
