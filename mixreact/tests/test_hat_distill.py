"""HAT contracts on CPU. No PHC, Isaac Gym or third-party weights required."""
from importlib.util import find_spec
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from controller import load_student
from hat import distill


class HATTests(unittest.TestCase):
    def install_fake(self, name, module):
        # Restoring all of sys.modules would unload PyTorch's lazy operator registrations.
        if name in sys.modules:
            self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            self.addCleanup(sys.modules.pop, name, None)
        sys.modules[name] = module

    def test_composed_action_has_no_softmax_or_teacher_gradient(self):
        def teacher(obs, idx):
            return None, [obs[:, :69]*factor for factor in (1, 2, 3)]

        obs = torch.ones(2, 934, requires_grad=True)
        action, _, _ = distill.compute_teacher_action(
            obs, teacher, lambda x: x.new_tensor([[2., 0., -1.], [0., 3., 0.]]),
            torch.nn.Identity(), torch.nn.Identity())
        self.assertFalse(action.requires_grad)
        torch.testing.assert_close(action, torch.tensor([[-1.], [6.]]).expand(2, 69))

    def test_reference_uses_next_motion_time_with_offsets(self):
        def query(ids, times, offset):
            torch.testing.assert_close(times, torch.tensor([2.1]))
            return dict(rg_pos=torch.ones(1, 358), rb_rot=None, body_vel=None, body_ang_vel=None)

        task = SimpleNamespace(num_envs=1, progress_buf=torch.tensor([2]), dt=1/30,
                               _motion_start_times=1.5, _motion_start_times_offset=.5,
                               _get_state_from_motionlib_cache=query, _sampled_motion_ids=[7],
                               _global_offset=0, humanoid_type='smpl', humanoid_shapes=torch.ones(1, 16),
                               humanoid_limb_and_weights=None, _local_root_obs=True, _root_height_obs=True,
                               _has_upright_start=True, _has_shape_obs=False, _has_limb_weight_obs=False)
        api = SimpleNamespace(compute_humanoid_observations_smpl_max=lambda positions, *args: positions)
        self.install_fake('phc.env.tasks.humanoid', api)
        torch.testing.assert_close(distill.build_next_gt_obs(task, 'cpu'), torch.ones(1, 358))

    @unittest.skipUnless(all(find_spec(m) for m in ('tensorboard', 'easydict', 'omegaconf')),
                         'optional HAT dependencies not installed')
    def test_online_update_reset_checkpoint_and_resume(self):
        class PNN(torch.nn.Module):
            def forward(self, obs, idx):
                return None, [obs.new_full((2, 69), 20.)]*3

        class Composer(torch.nn.Module):
            def forward(self, obs):
                return obs.new_ones((2, 3))

        class Simulator:
            def __init__(self):
                self.task = SimpleNamespace(dt=1/30, obs_buf=torch.zeros(2, 934))
                self.actions = []

            def reset(self, indices=None):
                self.task.obs_buf[indices] = 0

            def step(self, action):
                self.actions.append(action.clone())
                self.task.obs_buf.add_(1.)
                return None, torch.zeros(2), torch.tensor([True, False]), {}

        env = Simulator()
        loader = SimpleNamespace(load_pnn=lambda *a, **kw: PNN(), load_mcp_mlp=lambda *a, **kw: Composer())
        phc = SimpleNamespace(run_hydra=SimpleNamespace(create_rlgpu_env=lambda: env))
        modules = {'phc': phc, 'phc.run_hydra': phc.run_hydra, 'phc.learning.network_loader': loader,
                   'phc.utils.flags': SimpleNamespace(flags=SimpleNamespace())}
        for name, module in modules.items():
            self.install_fake(name, module)
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(distill, 'prepare_cuda', return_value=torch.device('cpu')), \
                patch.object(distill, 'build_next_gt_obs', return_value=torch.ones(2, 358)), \
                patch.object(sys, 'path', sys.path.copy()), patch.dict(os.environ, WORLD_SIZE='1', RANK='0'):
            root = Path(tmp).resolve()
            (root/'phc').mkdir()
            (root/'phc/run_hydra.py').touch()
            (root/'motion.pkl').touch()
            torch.save({'running_mean_std': {'running_mean': torch.zeros(934), 'running_var': torch.ones(934)}},
                       root/'teacher.pt')
            argv = ['distill.py', '--phc-root', tmp, '--teacher-ckpt', str(root/'teacher.pt'),
                    '--composer-ckpt', str(root/'teacher.pt'), '--motion-file', str(root/'motion.pkl'),
                    '--dim', '32', '--heads', '4', '--layers', '1', '--num-envs', '2']
            first = root/'a/checkpoints/student_step_00000002.pt'
            try:
                with patch.object(sys, 'argv', argv+['--run-dir', str(root/'a'), '--smoke']):
                    distill.main()
                with patch.object(sys, 'argv', argv+['--run-dir', str(root/'b'), '--max-steps', '4',
                                                     '--resume', str(first)]):
                    distill.main()
            finally:
                os.chdir(cwd)
            self.assertEqual(len(env.actions), 4)
            self.assertTrue(all(not a.requires_grad and a.abs().max() < 60 for a in env.actions))
            final = root/'b/checkpoints/student_step_00000003.pt'
            policy = load_student(final, 'cpu')
            self.assertEqual(policy(torch.zeros(2, 16, 358), torch.ones(2, 1, 358)).shape, (2, 1, 69))
            self.assertFalse(torch.equal(load_student(first, 'cpu').action_query, policy.action_query))
