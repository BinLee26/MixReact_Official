"""HERO single-condition configuration and independent DiP raw updates."""
import copy
import os
import unittest
from unittest import mock

import torch
from torch import nn

from configuration import defaults, validate, REMOVED_ROUTER_FIELDS
from train import (make_optimizers, set_learning_rates, slice_context, update,
                   validate_raw_progress)


torch.set_num_threads(2)


class TinyVQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.fresh = nn.Parameter(torch.tensor(1.))
        self.backbone = nn.Parameter(torch.tensor(2.))

    def parameter_groups(self, new_lr, backbone_lr):
        return [dict(params=[self.fresh], lr=new_lr),
                dict(params=[self.backbone], lr=backbone_lr)]


class TrainingProbe(nn.Module):
    """Small real Adam updates, with observable cache, precision and EMA timing."""
    def __init__(self):
        super().__init__()
        self.vq = TinyVQ()
        self.raw = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.raw.weight.fill_(1.)
        self.raw_ema = copy.deepcopy(self.raw).requires_grad_(False)
        self.register_buffer('raw_ema_updates', torch.tensor(0, dtype=torch.long))
        self.visits = []
        self.ema_inputs = []

    def training_vq_loss(self, batch):
        inputs = batch['target'].float()
        output = inputs * self.vq.fresh + self.vq.backbone
        loss = (output * torch.rand_like(output)).square().mean()
        context = dict(memory=(output.unsqueeze(-1),),
                       nested=[dict(active=torch.ones(len(output), 3, dtype=torch.bool))],
                       scalar=torch.tensor(7.), name='cached VQ')
        return loss, dict(motion=loss.detach()), context

    def training_raw_loss(self, batch, context, raw_seed):
        self.assert_context(context, len(batch['target']))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(raw_seed)
            # Force a random raw operation without changing the caller's RNG.
            noise = torch.randn(len(batch['raw']), 1)
            prediction = self.raw(batch['raw'][:, 0, :1].float() + noise)
            loss = prediction.square().mean()
            self.visits.append(dict(size=len(batch['raw']), loss=float(loss.detach()),
                                    autocast=torch.is_autocast_enabled('cpu'),
                                    dtype=prediction.dtype, seed=raw_seed,
                                    vq=self.vq.fresh.detach().clone(),
                                    indices=batch['target'][:, 0].clone()))
            return loss, dict(raw_mse=loss.detach(), ddpm_t_mean=prediction.detach().mean())

    @staticmethod
    def assert_context(context, size):
        assert context['memory'][0].shape[0] == size
        assert context['nested'][0]['active'].shape == (size, 3)
        assert not context['memory'][0].requires_grad
        assert context['scalar'].ndim == 0
        assert context['name'] == 'cached VQ'

    @torch.no_grad()
    def update_raw_ema(self):
        self.ema_inputs.append(self.raw.weight.clone())
        self.raw_ema.weight.mul_(.9999).add_(self.raw.weight, alpha=.0001)
        self.raw_ema_updates.add_(1)


def batch(size=5):
    return dict(target=torch.arange(1, size+1)[:, None], lengths=torch.ones(size, dtype=torch.long),
                raw=torch.full((size, 2, 358), 10.), frame_lengths=torch.full((size,), 2),
                bundle=object(), dataset=['unused'] * size)


def config():
    with mock.patch.dict(os.environ, {}, clear=True):
        cfg = defaults()
    cfg['raw_batch_size'] = 2
    return cfg


class RawConfigurationTests(unittest.TestCase):
    def test_defaults_align_raw_with_dip_and_exhaustive_ddp_epochs(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = defaults()
        validate(cfg)
        self.assertEqual((cfg['epochs'], cfg['batch_size'], cfg['steps'], cfg['cfg_scale']),
                         (500, 1024, 8, 1.))
        self.assertEqual((cfg['ddpm_steps'], cfg['raw_batch_size'], cfg['raw_dropout'],
                          cfg['raw_cfg_scale'], cfg['raw_ema_decay']), (10, 1024, .1, 7.5, .9999))
        self.assertEqual((cfg['generator_history'], cfg['prediction_horizon'],
                          cfg['replan_interval'], cfg['fps']), (30, 60, 60, 30))
        self.assertFalse(cfg['raw_amp'])
        self.assertEqual(cfg['raw_cond_drop_prob'], .1)
        self.assertIsNone(cfg['raw_grad_clip'])
        self.assertEqual(cfg['raw_training_budget'], 'exhaustive_offset_windows')
        self.assertEqual(cfg['window_stride'],30)
        self.assertEqual(cfg['conditioning'], 'hero_single_shared')
        self.assertFalse(cfg['joint_eval'])
        self.assertFalse(set(cfg).intersection(REMOVED_ROUTER_FIELDS))
        self.assertEqual(cfg['learning_rate'],2e-4)
        self.assertFalse(cfg['pretrained'])
        self.assertFalse(cfg['amp'])
        self.assertEqual(cfg['cond_drop_prob'],0.)
        self.assertEqual(cfg['vq_mask_prob'],.5)
        self.assertEqual(cfg['vq_loss_reduction'],'masked_token_mean')
        self.assertNotIn('backbone_lr',cfg)

    def test_router_configs_and_environment_flags_cannot_silently_resume(self):
        for key in REMOVED_ROUTER_FIELDS:
            with self.subTest(key=key):
                cfg = config(); cfg[key] = 0
                with self.assertRaisesRegex(ValueError, 'removed router settings'):
                    validate(cfg)
                with mock.patch.dict(os.environ, {key.upper(): '0'}, clear=True):
                    with self.assertRaisesRegex(ValueError, 'no router settings'):
                        defaults()
        old = config(); old.pop('conditioning')
        with self.assertRaisesRegex(ValueError, 'old routed runs require a new RUN_DIR'):
            validate(old)

    def test_joint_eval_is_rejected_before_assets_or_training(self):
        cfg = config(); cfg['joint_eval'] = True
        with self.assertRaisesRegex(ValueError, 'exactly one condition'):
            validate(cfg)
        with mock.patch.dict(os.environ, {'JOINT_EVAL': '1'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'JOINT_EVAL must be 0'):
                validate(defaults())

    def test_router_warm_start_is_not_treated_as_hero_initialization(self):
        cfg = config(); cfg['warmstart_checkpoint'] = '/path/to/old_router.pt'
        with self.assertRaisesRegex(ValueError, 'use INIT_CHECKPOINT'):
            validate(cfg)

    def test_training_log_schema_contains_only_current_objectives(self):
        from training_loop import LOSS_COLUMNS
        self.assertFalse(set(LOSS_COLUMNS).intersection(
            ('anchor', 'pair', 'quality', 'distill', 'corrupt_fraction', 'joint_fraction', 'agreement')))
        for name in ('motion', 'accuracy', 'mask_fraction', 'raw_loss', 'raw_mse', 'raw_step', 'raw_optimizer_steps'):
            self.assertIn(name, LOSS_COLUMNS)

    def test_raw_loader_condition_selection_does_not_advance_vq_rng(self):
        from training_loop import loader
        cfg = config(); cfg['raw_batch_size'] = 8; cfg['num_workers'] = 0
        cfg['batch_size'] = 8
        # Same generator-facing contract as production window_collate; the
        # test isolates loader selection from feature I/O and model randomness.
        def select(items, condition_generator=None):
            return dict(indices=torch.tensor(items),
                        selected=torch.randint(2, (len(items),), generator=condition_generator))
        def consume(branch, epoch, rank):
            return list(loader(list(range(96)), select, cfg, branch, epoch, rank, 3))
        torch.manual_seed(720)
        before = torch.get_rng_state().clone()
        first = consume('raw', 4, 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        second = consume('raw', 4, 0)
        for actual, expected in zip(first, second):
            for key in actual:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        selected = torch.cat([item['selected'] for item in first])
        other_rank = torch.cat([item['selected'] for item in consume('raw', 4, 1)])
        other_epoch = torch.cat([item['selected'] for item in consume('raw', 5, 0)])
        self.assertFalse(torch.equal(selected, other_rank))
        self.assertFalse(torch.equal(selected, other_epoch))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        consume('vq', 4, 0)
        self.assertFalse(torch.equal(before, torch.get_rng_state()))

    def test_protocol_and_conditional_sampling_validation(self):
        for key, value in [('ddpm_steps', 50), ('generator_history', 0), ('raw_amp', True),
                           ('raw_weight_decay', .01), ('raw_grad_clip', 1.),
                           ('raw_lr_schedule', 'cosine'), ('raw_ema_decay', .99),
                           ('raw_batch_size', 0), ('raw_batch_size', 1.5),
                           ('raw_cfg_scale', float('nan'))]:
            with self.subTest(key=key):
                cfg = config(); cfg[key] = value
                with self.assertRaises(ValueError):
                    validate(cfg)
        cfg = config(); cfg['raw_cond_drop_prob'] = 0
        with self.assertRaisesRegex(ValueError, 'CFG requires'):
            validate(cfg)
        cfg['raw_cfg_scale'] = 1.
        validate(cfg)
        cfg['cfg_scale'] = 2.; cfg['cond_drop_prob'] = 0
        with self.assertRaisesRegex(ValueError, 'VQ CFG requires'):
            validate(cfg)

    def test_raw_adam_has_constant_lr_and_no_weight_decay(self):
        cfg = config(); model = TrainingProbe()
        optimizers = make_optimizers(model, cfg)
        for epoch in (1, 5, 100, 500):
            set_learning_rates(optimizers, cfg, epoch)
            self.assertEqual(optimizers[1].param_groups[0]['lr'], 1e-4)
            self.assertEqual(optimizers[0].param_groups[0]['lr'],2e-4)
        self.assertEqual(len(optimizers[0].param_groups),1)
        raw = optimizers[1].param_groups[0]
        self.assertEqual((raw['weight_decay'], raw['betas']), (0., (.9, .999)))
        self.assertEqual(optimizers[0].param_groups[0]['weight_decay'], .01)
        self.assertEqual(optimizers[0].param_groups[0]['lr'], cfg['learning_rate'])


class RawUpdateTests(unittest.TestCase):
    def test_subbatch_updates_ema_weighted_metrics_and_vq_rng_identity(self):
        cfg = config(); model = TrainingProbe(); reference = copy.deepcopy(model)
        optimizers = make_optimizers(model, cfg); reference_opts = make_optimizers(reference, cfg)
        data = batch(); initial_vq = model.vq.fresh.detach().clone()
        for step in range(3):
            seed = 100 + step
            torch.manual_seed(seed)
            reference_opts[0].zero_grad(set_to_none=True)
            loss, _, _ = reference.training_vq_loss(data)
            loss.backward()
            reference_opts[0].step()
            expected_rng = torch.get_rng_state().clone()
            torch.manual_seed(seed)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                metrics = update(model, data, optimizers, cfg, step, torch.device('cpu'))
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
            for actual, expected in zip(model.vq.parameters(), reference.vq.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name in ('step', 'exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(optimizers[0].state[actual][name],
                                               reference_opts[0].state[expected][name], rtol=0, atol=0)
            visits = model.visits[-3:]
            self.assertEqual([v['size'] for v in visits], [2, 2, 1])
            self.assertEqual(torch.cat([v['indices'] for v in visits]).tolist(), [1, 2, 3, 4, 5])
            self.assertTrue(all(not v['autocast'] and v['dtype'] == torch.float32 for v in visits))
            self.assertTrue(all(torch.equal(v['vq'], initial_vq) for v in visits))
            self.assertEqual(metrics['raw_optimizer_steps'], 3)
            self.assertAlmostEqual(metrics['raw_loss'], sum(v['loss']*v['size'] for v in visits)/5)
            self.assertGreater(metrics['raw_grad_norm'], 1.)
            self.assertGreater(float(model.raw.weight.grad.norm()), 1.)
            validate_raw_progress(model, optimizers[1], (step+1)*3)
            initial_vq = model.vq.fresh.detach().clone()
        expected_ema = torch.ones_like(model.raw.weight)
        for value in model.ema_inputs:
            expected_ema.mul_(.9999).add_(value, alpha=.0001)
        torch.testing.assert_close(model.raw_ema.weight, expected_ema, rtol=0, atol=0)
        self.assertEqual([v['seed'] for v in model.visits],
                         list(range(cfg['seed']+1900003, cfg['seed']+1900003+9)))

    def test_checkpoint_resume_preserves_adam_ema_counter_and_next_update(self):
        cfg = config(); model = TrainingProbe(); optimizers = make_optimizers(model, cfg)
        update(model, batch(), optimizers, cfg, 0, torch.device('cpu'))
        checkpoint = copy.deepcopy(dict(model=model.state_dict(), raw_step=3,
                                         optimizers=[o.state_dict() for o in optimizers]))
        restored = TrainingProbe(); restored.load_state_dict(checkpoint['model'])
        restored_optimizers = make_optimizers(restored, cfg)
        for opt, state in zip(restored_optimizers, checkpoint['optimizers']):
            opt.load_state_dict(state)
        validate_raw_progress(restored, restored_optimizers[1], checkpoint['raw_step'])
        for wrong in (2, 4, -1, True):
            with self.assertRaises(ValueError):
                validate_raw_progress(restored, restored_optimizers[1], wrong)
        torch.manual_seed(44); update(model, batch(), optimizers, cfg, 1, torch.device('cpu'))
        torch.manual_seed(44); update(restored, batch(), restored_optimizers, cfg, 1, torch.device('cpu'))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
        validate_raw_progress(restored, restored_optimizers[1], 6)

    def test_context_slicing_detaches_only_the_selected_rows(self):
        source = torch.arange(15.).reshape(5, 3).requires_grad_(True)
        sliced = slice_context({'nested': ([source],), 'flag': True, 'scalar': torch.tensor(2.)}, 2, 4)
        torch.testing.assert_close(sliced['nested'][0][0], source[2:4])
        self.assertFalse(sliced['nested'][0][0].requires_grad)
        self.assertEqual(source.shape, (5, 3))
        self.assertTrue(sliced['flag'])
        self.assertEqual(sliced['scalar'].item(), 2.)

    def test_actual_joint_model_split_updates_preserve_hero(self):
        from models.multimodal_obs import ConditionBundle
        from vq_model import HEROModel
        from model import JointModel
        torch.manual_seed(30)
        vq = HEROModel(dict(codebook_size=512, code_dim=32, latent_dim=32, layers=2, heads=4,
                           dropout=.2, cond_dim=32, text_vocab_size=10, audio_vocab_size=10))
        model = JointModel(vq.model_args, dict(state_mean=[0.]*358, state_std=[1.]*358),
                           raw_dropout=.2, history_frames=30, prediction_frames=60,
                           use_raw_ema=True, _vq=vq).train()
        reference = copy.deepcopy(model.vq).train()
        cfg = config(); cfg['raw_batch_size'] = 1
        optimizers = make_optimizers(model, cfg)
        reference_opt = torch.optim.AdamW(
            reference.parameter_groups(cfg['learning_rate']), weight_decay=.01)
        active = torch.eye(3, dtype=torch.bool)
        condition = ConditionBundle(text_ids=torch.zeros(3, 5, dtype=torch.long),
            text_mask=active[:, :1].expand(-1, 5), audio_ids=torch.zeros(3, 1, dtype=torch.long),
            audio_levels=torch.zeros(3, 1, dtype=torch.long), video_memory=torch.randn(3, 4, 512),
            branch=torch.tensor([0, 0, 1]), text_features=torch.randn(3, 5, 768),
            audio_features=torch.randn(3, 1, 1024), text_feature_mask=active[:, :1].expand(-1, 5),
            audio_feature_mask=active[:, 1:2], video_feature_mask=active[:, 2:3].expand(-1, 4),
            modality_mask=active)
        data = dict(target=torch.tensor([[1, 2, 3], [30, 31, 32], [100, 101, 102]]),
                    lengths=torch.tensor([3, 3, 3]), raw=torch.randn(3, 13, 358),
                    frame_lengths=torch.tensor([13, 12, 13]), bundle=condition)
        torch.manual_seed(81)
        loss, _ = reference.loss(data['target'], data['lengths'], data['bundle'])
        loss.backward()
        reference_opt.step()
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(81)
        with mock.patch.object(model, 'training_raw_loss', wraps=model.training_raw_loss) as spy:
            result = update(model, data, optimizers, cfg, 0, torch.device('cpu'))
        self.assertEqual(spy.call_count, len(data['target']))
        self.assertEqual(result['raw_optimizer_steps'], len(data['target']))
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, model.vq.state_dict()[key], rtol=0, atol=0)
        for actual, expected in zip(model.vq.parameters(), reference.parameters()):
            for name in ('step', 'exp_avg', 'exp_avg_sq'):
                if name in reference_opt.state[expected]:
                    torch.testing.assert_close(optimizers[0].state[actual][name],
                                               reference_opt.state[expected][name], rtol=0, atol=0)
        validate_raw_progress(model, optimizers[1], len(data['target']))


if __name__ == '__main__':
    unittest.main()
