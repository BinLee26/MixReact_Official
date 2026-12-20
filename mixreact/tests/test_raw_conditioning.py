"""Raw semantic dropout is independent of v4 condition augmentation and RNG."""
import copy
from dataclasses import fields
import unittest
from unittest import mock

import torch

from model import JointModel
from train import slice_bundle
from test_joint import batch
from test_v4_conditioning import model as vq_model


torch.set_num_threads(2)


def model(drop=.1):
    vq = vq_model()
    # Make dropout during a training-mode feature read observably incorrect.
    for block in vq.base.blocks:
        block.self_attn.dropout = .4
    net = JointModel(vq.model_args, dict(state_mean=[0.]*358, state_std=[1.]*358),
                     raw_dropout=.2, raw_cond_drop_prob=drop, _vq=vq).train()
    with torch.no_grad():
        net.raw.output.weight.normal_(std=.02)
    return net


def capture_raw(net, data, context, seed):
    seen = []
    handle = net.raw.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append((args, kwargs)), with_kwargs=True)
    try:
        result = net.training_raw_loss(data, context, seed)
    finally:
        handle.remove()
    return result, seen[0]


def tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)


class RawConditioningTests(unittest.TestCase):
    def test_original_conditions_replace_augmented_context_in_eval_read_only_cache(self):
        net = model(drop=0.); data = batch()
        net.vq.base.blocks[0].eval()  # Preserve even intentionally mixed modes.
        modes = [module.training for module in net.vq.modules()]
        before = torch.get_rng_state().clone()
        observations = []
        real_context = net.vq.context
        def observe_context(*args, **kwargs):
            observations.append((torch.is_grad_enabled(), [m.training for m in net.vq.modules()]))
            return real_context(*args, **kwargs)
        with mock.patch.object(net.vq, 'context', side_effect=observe_context):
            (loss, _), (args, _) = capture_raw(net, data, {'invalid_augmented_context': object()}, 28)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertEqual([module.training for module in net.vq.modules()], modes)
        self.assertEqual(observations, [(False, [False]*len(modes))])
        cache = args[3]
        self.assertTrue(all(not value.requires_grad for value in tensors(cache)))
        self.assertTrue(torch.equal(cache['context']['active'], data['bundle'].modality_mask))
        net.vq.eval()
        with torch.no_grad():
            expected = net.cache_codes(data['target'], data['lengths'], net.vq.context(data['bundle']))
        for actual, target in zip(tensors(cache), tensors(expected)):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
        for module, training in zip(net.vq.modules(), modes):
            module.training = training
        (other_loss, _), _ = capture_raw(net, data, {'different_poison': float('nan')}, 28)
        torch.testing.assert_close(loss, other_loss, rtol=0, atol=0)
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in net.vq.parameters()))
        self.assertGreater(float(net.raw.input.weight.grad.norm()), 0.)

    def test_condition_dropout_preserves_history_codes_noise_and_positions(self):
        net = model(drop=0.); data = batch()
        (_, _), (conditional_args, conditional_kwargs) = capture_raw(net, data, {}, 31)
        net.raw_cond_drop_prob = 1.
        (_, _), (null_args, null_kwargs) = capture_raw(net, data, {}, 31)
        self.assertFalse(bool(null_args[3]['context']['active'].any()))
        self.assertTrue(bool(conditional_args[3]['context']['active'].any()))
        for index in (0, 1, 2):  # x_t, timestep, future lengths
            torch.testing.assert_close(conditional_args[index], null_args[index], rtol=0, atol=0)
        self.assertTrue(torch.equal(null_args[3]['ids'], data['target']))
        self.assertTrue(torch.equal(null_args[3]['lengths'], data['lengths']))
        self.assertEqual(null_kwargs['history'].shape, (3, 30, 358))
        self.assertGreater(float(null_kwargs['history'].abs().sum()), 0.)
        for key in ('history', 'frame_positions'):
            torch.testing.assert_close(conditional_kwargs[key], null_kwargs[key], rtol=0, atol=0)

    def test_drop_probability_uses_independent_raw_random_stream(self):
        net = model(drop=.1); data = batch()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            expected_drop = torch.rand(len(data['target'])) < .1
        self.assertTrue(bool(expected_drop.any()) and bool((~expected_drop).any()))
        before = torch.get_rng_state().clone()
        (_, _), (args, _) = capture_raw(net, data, {'active': torch.zeros(3, 3)}, 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        expected_active = data['bundle'].modality_mask & ~expected_drop[:, None]
        self.assertTrue(torch.equal(args[3]['context']['active'], expected_active))

    def test_cache_failure_restores_modes_and_rng(self):
        net = model(); data = batch()
        net.vq.base.blocks[0].eval()
        modes = [m.training for m in net.vq.modules()]
        before = torch.get_rng_state().clone()
        with mock.patch.object(net, 'cache_codes', side_effect=RuntimeError('intentional cache failure')):
            with self.assertRaisesRegex(RuntimeError, 'intentional cache failure'):
                net.training_raw_loss(data, {}, 0)
        self.assertEqual([m.training for m in net.vq.modules()], modes)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_bundle_slicing_preserves_field_types_and_original_rows(self):
        value = batch()['bundle']; original = copy.deepcopy(value)
        selected = slice_bundle(value, 1, 3)
        self.assertIs(type(selected), type(value))
        for field in fields(value):
            full, result = getattr(value, field.name), getattr(selected, field.name)
            if torch.is_tensor(full):
                torch.testing.assert_close(result, full[1:3], rtol=0, atol=0)
                torch.testing.assert_close(full, getattr(original, field.name), rtol=0, atol=0)
            else:
                self.assertEqual(result, full)


if __name__ == '__main__':
    unittest.main()
