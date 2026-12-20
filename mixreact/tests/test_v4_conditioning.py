"""Single-condition HERO behavior, masked CE, gradients and checkpoint resume."""
import copy
from dataclasses import fields
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import torch
from torch.nn import functional as F
import common
from models.multimodal_obs import ConditionBundle
from vq_model import HEROModel, MACRModel, VQ_VERSION, load_model

torch.set_num_threads(2)


def model(cond_drop_prob=.1):
    torch.manual_seed(30)
    return HEROModel(dict(codebook_size=512, code_dim=32, latent_dim=32, layers=2, heads=4,
        dropout=0., cond_dim=32, text_vocab_size=10, audio_vocab_size=10),
        cond_drop_prob=cond_drop_prob)


def bundle(active):
    active = torch.tensor(active, dtype=torch.bool)
    b = len(active)
    return ConditionBundle(text_ids=torch.zeros(b, 5, dtype=torch.long), text_mask=active[:, :1].expand(-1, 5),
        audio_ids=torch.zeros(b, 1, dtype=torch.long), audio_levels=torch.zeros(b, 1, dtype=torch.long),
        video_memory=torch.randn(b, 4, 512), branch=active[:, 2].long(),
        text_features=torch.randn(b, 5, 768), audio_features=torch.randn(b, 1, 1024),
        text_feature_mask=active[:, :1].expand(-1, 5), audio_feature_mask=active[:, 1:2],
        video_feature_mask=active[:, 2:3].expand(-1, 4), modality_mask=active)


def slice_bundle(value, index):
    return ConditionBundle(**{f.name: (getattr(value, f.name)[index] if torch.is_tensor(getattr(value, f.name))
        else getattr(value, f.name)) for f in fields(value)})


class ConditioningTests(unittest.TestCase):
    def test_each_modality_and_explicit_selection_metadata(self):
        net = model().eval()
        cond = bundle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        lengths = torch.tensor([1, 2, 3])
        ids = net.generate(lengths, cond, steps=2, cfg_scale=2.)
        valid = torch.arange(3)[None] < lengths[:, None]
        self.assertTrue(bool(((ids[valid] >= 0) & (ids[valid] < 512)).all()))
        self.assertTrue(bool((ids[~valid] == 513).all()))
        torch.testing.assert_close(net.last_routing, cond.modality_mask.float())
        context = net.context(cond)
        self.assertEqual(context['memory'].shape, (3, 10, 32))
        self.assertEqual((~context['padding']).sum(-1).tolist(), [5, 1, 4])
        torch.testing.assert_close(context['selected'], cond.modality_mask)

    def test_reject_empty_multiple_and_wrong_dataset_branch(self):
        net = model().eval()
        for choice in ([[0, 0, 0]], [[1, 1, 0]], [[1, 0, 1]]):
            with self.subTest(choice=choice), self.assertRaisesRegex(ValueError, 'exactly one'):
                net.generate(torch.tensor([2]), bundle(choice))
        cond = bundle([[0, 0, 1]])
        cond.branch.zero_()
        with self.assertRaisesRegex(ValueError, 'branch'):
            net.context(cond)
        cond = bundle([[1, 0, 0]])
        cond.text_feature_mask = torch.zeros(1, 5, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, 'no valid'):
            net.context(cond)

    def test_masked_nan_invariance_and_active_nan_rejection(self):
        net = model().eval()
        cond = bundle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        cond.text_feature_mask = cond.text_feature_mask.clone()
        cond.text_feature_mask[0, -1] = False
        ids, lengths = torch.full((3, 3), 512), torch.tensor([3, 3, 3])
        reference = net(ids, lengths, net.context(cond))
        changed = copy.deepcopy(cond)
        for name, mask_name, column in [('text_features', 'text_feature_mask', 0),
                                      ('audio_features', 'audio_feature_mask', 1),
                                      ('video_memory', 'video_feature_mask', 2)]:
            feature = getattr(changed, name)
            invalid = ~getattr(changed, mask_name) | ~changed.modality_mask[:, column:column+1]
            feature.masked_fill_(invalid[..., None], float('nan'))
            # Even an unselected but apparently valid stream must be harmless.
            mask = getattr(changed, mask_name).clone()
            mask[~changed.modality_mask[:, column]] = True
            setattr(changed, mask_name, mask)
        torch.testing.assert_close(reference, net(ids, lengths, net.context(changed)), rtol=0, atol=0)
        changed.text_features[0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite active'):
            net.context(changed)

    def test_null_memory_is_safe_feature_independent_and_keeps_selection(self):
        net = model().eval()
        cond = bundle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        ids, lengths = torch.full((3, 3), 512), torch.tensor([3, 3, 3])
        drops = torch.ones(3, dtype=torch.bool)
        context = net.context(cond, drops)
        self.assertFalse(bool(context['active'].any()))
        torch.testing.assert_close(context['selected'], cond.modality_mask)
        self.assertFalse(bool(context['padding'].all(-1).any()))
        expected = net.base.memory_projection.bias.expand_as(context['memory'])
        torch.testing.assert_close(context['memory'][~context['padding']], expected[~context['padding']])
        reference = net(ids, lengths, context)
        cond.text_features.normal_(); cond.audio_features.normal_(); cond.video_memory.normal_()
        torch.testing.assert_close(reference, net(ids, lengths, net.context(cond, drops)), rtol=0, atol=0)
        self.assertTrue(torch.isfinite(reference).all())

    def test_context_and_logits_match_original_hero_on_valid_inputs(self):
        net = model().eval()
        cond = bundle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        ids, lengths = torch.full((3, 3), 512), torch.tensor([3, 3, 3])
        parts = net.base.condition.encode_parts(cond)
        memory, padding = net.base.condition.memory_from_parts(parts)
        expected_memory = net.base.memory_projection(memory).masked_fill(padding[..., None], 0.)
        context = net.context(cond)
        torch.testing.assert_close(context['memory'], expected_memory, rtol=0, atol=0)
        torch.testing.assert_close(context['padding'], padding)
        expected_logits = net.base(ids, lengths, cond).transpose(1, 2)
        torch.testing.assert_close(net(ids, lengths, context), expected_logits, rtol=1e-5, atol=2e-6)

    def test_one_encoding_and_one_condition_attention_per_layer(self):
        net = model().eval(); cond = bundle([[1, 0, 0], [0, 0, 1]])
        calls = []
        handles = [block.cross_attn.register_forward_pre_hook(lambda module, args:
            calls.append((args[0].shape, args[1].shape, args[1].data_ptr()))) for block in net.base.blocks]
        try:
            with mock.patch.object(net.base.condition, 'encode_parts', wraps=net.base.condition.encode_parts) as encode:
                context = net.context(cond)
                net(torch.full((2, 3), 512), torch.tensor([3, 3]), context)
                self.assertEqual(encode.call_count, 1)
            self.assertEqual(len(calls), 2)
            for query, memory, address in calls:
                self.assertEqual(query, (2, 3, 32))
                self.assertEqual(memory, (2, 10, 32))
                self.assertEqual(address, context['memory'].data_ptr())
        finally:
            for handle in handles: handle.remove()

    def test_padding_does_not_change_valid_predictions(self):
        net = model().eval(); cond = bundle([[1, 0, 0], [0, 0, 1]])
        ids = torch.tensor([[512, 4, 512, 500, 200], [512, 512, 8, 1, 512]])
        result = net(ids, torch.tensor([3, 5]), net.context(cond))
        alone = net(ids[:1, :3], torch.tensor([3]), net.context(slice_bundle(cond, slice(0, 1))))
        torch.testing.assert_close(result[:1, :3], alone, rtol=1e-5, atol=2e-6)
        self.assertTrue(bool((result[0, 3:] == 0).all()))

    def test_loss_is_hero_masked_token_mean_with_gradients(self):
        net = model(cond_drop_prob=0.).train()
        cond = bundle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        ids = torch.tensor([[1, 2, 3, 513], [30, 31, 32, 33], [100, 101, 102, 513]])
        lengths, dataset = torch.tensor([3, 4, 3]), torch.tensor([0, 0, 1])
        captured = {}
        before = net.register_forward_pre_hook(lambda module, args: captured.update(noisy=args[0]))
        after = net.register_forward_hook(lambda module, args, result: captured.update(logits=result))
        try:
            loss, diag = net.loss(ids, lengths, cond, dataset=dataset)
        finally:
            before.remove(); after.remove()
        masked = captured['noisy'].eq(512)
        self.assertTrue(bool(masked.any(-1).all()))
        expected = F.cross_entropy(captured['logits'][masked], ids[masked])
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        self.assertEqual(set(diag), {'motion', 'accuracy', 'mask_fraction'})
        loss.backward()
        for projection in (net.base.condition.text_feature_projection,
                           net.base.condition.audio_feature_projection,
                           net.base.condition.video_projection):
            self.assertTrue(torch.isfinite(projection.weight.grad).all())
            self.assertGreater(float(projection.weight.grad.norm()), 0.)
        for parameter in net.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_all_dropped_backward_remains_connected(self):
        net = model().train(); cond = bundle([[1, 0, 0]])
        result = net(torch.full((1, 3), 512), torch.tensor([3]),
                     net.context(cond, torch.ones(1, dtype=torch.bool)))
        result.square().mean().backward()
        for parameter in net.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_no_router_parameters_and_reject_old_constructor_arguments(self):
        net = model()
        forbidden = ('router', 'slot', 'anchor', 'quality', 'pair_head', 'distill')
        self.assertFalse(any(any(word in name for word in forbidden) for name, _ in net.named_parameters()))
        self.assertIs(MACRModel, HEROModel)
        for name, value in [('slots', 4), ('anchor_weight', .2), ('ablation', 'full')]:
            with self.subTest(name=name), self.assertRaises(TypeError):
                HEROModel(net.model_args['base_config'], **{name: value})
        groups = net.parameter_groups(1e-3)
        self.assertEqual(len(groups), 1)
        self.assertEqual({id(p) for p in groups[0]['params']}, {id(p) for p in net.parameters() if p.requires_grad})

    def test_sampler_never_changes_committed_codes(self):
        net = model().eval(); cond = bundle([[1, 0, 0]])
        observed = []
        handle = net.register_forward_pre_hook(lambda module, args: observed.append(args[0].clone()))
        try:
            generated = net.generate(torch.tensor([20]), cond, steps=8)
        finally:
            handle.remove()
        self.assertEqual(len(observed), 8)
        for previous, current in zip(observed, observed[1:]+[generated]):
            committed = previous.lt(512)
            torch.testing.assert_close(previous[committed], current[committed])
        self.assertEqual([int(x.eq(512).sum()) for x in observed], [20, 17, 14, 11, 8, 6, 4, 2])
        self.assertTrue(bool((generated < 512).all()))
        with self.assertRaises(ValueError):
            net.generate(torch.tensor([3]), cond, temperature=0.)

    def test_checkpoint_roundtrip_and_legacy_rejection(self):
        net = model().eval(); cond = bundle([[0, 0, 1]])
        ids, lengths = torch.full((1, 3), 512), torch.tensor([3])
        reference = net(ids, lengths, net.context(cond))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'checkpoint.pt'
            payload = dict(model_version=VQ_VERSION, model=net.state_dict(), model_args=net.model_args)
            torch.save(payload, path)
            restored, _ = load_model(path, 'cpu'); restored.eval()
            torch.testing.assert_close(reference, restored(ids, lengths, restored.context(cond)), rtol=0, atol=0)
            payload['model_version'] = 4; torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, 'legacy MACR'):
                load_model(path, 'cpu')

    def test_optimizer_and_rng_resume_matches_next_step(self):
        net = model().train(); cond = bundle([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        ids = torch.tensor([[1, 2, 3], [30, 31, 32], [100, 101, 102]])
        lengths = torch.tensor([3, 3, 3])
        optimizer = torch.optim.AdamW(net.parameter_groups(1e-3))
        def step(current, opt):
            opt.zero_grad(set_to_none=True)
            loss, _ = current.loss(ids, lengths, cond)
            loss.backward(); opt.step()
            return loss.detach()
        step(net, optimizer)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'checkpoint.pt'
            torch.save(dict(model_version=VQ_VERSION, model=net.state_dict(), model_args=net.model_args,
                optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), path)
            expected = step(net, optimizer)
            restored, state = load_model(path, 'cpu'); restored.train()
            opt = torch.optim.AdamW(restored.parameter_groups(1e-3))
            opt.load_state_dict(state['optimizer']); torch.set_rng_state(state['rng'])
            torch.testing.assert_close(expected, step(restored, opt), rtol=0, atol=0)
            for a, b in zip(net.parameters(), restored.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
