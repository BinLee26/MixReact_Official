"""Simulator-independent rolling state references and HAT checkpoint loader."""
import numpy as np
import torch
from vendor.student import HAT
from rolling import HISTORY_LENGTH, PREDICTION_LENGTH, initial_history, append_history


def cpu(x):
    return x.detach().cpu().numpy().copy() if torch.is_tensor(x) else np.asarray(x).copy()


def select_plan_rows(plan, indices):
    """Subset an immutable prepared plan; all plan/cache tensors use batch axis 0."""
    batch_size = len(plan['frame_lengths'])
    def select(value):
        if torch.is_tensor(value):
            if value.ndim and value.shape[0] == batch_size:
                return value.index_select(0, indices.to(value.device))
            return value
        if isinstance(value, dict):
            return {key: select(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(select(item) for item in value)
        if isinstance(value, list):
            return [select(item) for item in value]
        return value
    return select(plan)


class RollingReferences:
    """Keep simulator history and per-motion future references aligned by identity.

    Prepared VQ batches retain their original sampling order. Environment rows
    may be reordered independently. Each target is the next state (global frame
    step+1); observe() must receive the actual post-action state before advancing.
    Completed rows are excluded from subsequent raw sampling. References retain
    the existing T+1 artifact convention, with actual initial state at index 0.
    """
    def __init__(self, generator, prepared_batches, keys, frame_counts, current,
                 sampling_seed, prediction_length=PREDICTION_LENGTH):
        if prediction_length != PREDICTION_LENGTH:
            raise ValueError('Rolling evaluation requires 60-frame planning horizons')
        if len(keys) != len(current) or len(set(keys)) != len(keys):
            raise ValueError('Invalid environment motion identities')
        if set(keys) != set(frame_counts) or any(int(frame_counts[key]) < 1 for key in keys):
            raise ValueError('Invalid per-motion execution lengths')
        prepared_keys = [key for batch_keys, _ in prepared_batches for key in batch_keys]
        if len(set(prepared_keys)) != len(prepared_keys) or set(prepared_keys) != set(keys):
            raise ValueError('Prepared VQ plans and environment identities differ')
        if not torch.isfinite(current).all():
            raise ValueError('Nonfinite initial actual State358')
        self.generator = generator
        self.prepared_batches = prepared_batches
        self.keys = list(keys)
        self.frame_counts = {key: int(frame_counts[key]) for key in keys}
        self.env_index = {key: index for index, key in enumerate(keys)}
        self.history = initial_history(current, HISTORY_LENGTH)
        self.prediction_length = prediction_length
        self.sampling_seed = sampling_seed
        self.step = 0
        self.awaiting_observation = False
        self.segments = {}
        self.references = {}
        self.generated_until = {key: 0 for key in keys}
        self.replanning_calls = 0
        for index, key in enumerate(keys):
            self.references[key] = current.new_zeros(self.frame_counts[key]+1, 358)
            self.references[key][0] = current[index]
        for batch_keys, plan in prepared_batches:
            if len(batch_keys) != len(plan['frame_lengths']):
                raise ValueError('Prepared VQ batch identity count differs')
            expected = [self.frame_counts[key]+1 for key in batch_keys]
            if plan['frame_lengths'].tolist() != expected:
                raise ValueError('Prepared VQ plans must cover execution T+1 frames')

    @property
    def active(self):
        return torch.tensor([self.step < self.frame_counts[key] for key in self.keys],
                            device=self.history.device, dtype=torch.bool)

    @torch.no_grad()
    def targets(self):
        if self.awaiting_observation:
            raise RuntimeError('Append the actual post-action observation before requesting another target')
        if not bool(self.active.any()):
            raise RuntimeError('All motion references have completed')
        if self.step % self.prediction_length == 0:
            for batch_index, (batch_keys, plan) in enumerate(self.prepared_batches):
                local_rows = [index for index, key in enumerate(batch_keys)
                              if self.step < self.frame_counts[key]]
                if not local_rows:
                    continue
                active_keys = [batch_keys[index] for index in local_rows]
                indices = torch.tensor(local_rows, device=plan['frame_lengths'].device, dtype=torch.long)
                subplan = select_plan_rows(plan, indices)
                env_rows = torch.tensor([self.env_index[key] for key in active_keys],
                                        device=self.history.device, dtype=torch.long)
                lengths = torch.tensor([min(self.prediction_length, self.frame_counts[key]-self.step)
                                        for key in active_keys], device=self.history.device, dtype=torch.long)
                offsets = torch.full_like(lengths, self.step+1)
                generated = self.generator.generate_segment(subplan, frame_lengths=lengths,
                    history=self.history.index_select(0, env_rows), frame_offsets=offsets,
                    raw_seed=self.sampling_seed+1900003+self.step*1009+batch_index)
                raw = generated['raw_state']
                if raw.shape != (len(active_keys), int(lengths.max()), 358) or not torch.isfinite(raw).all():
                    raise ValueError('Invalid generated rolling State358 segment')
                for index, key in enumerate(active_keys):
                    count = min(self.prediction_length, self.frame_counts[key]-self.step)
                    segment = raw[index, :count].clone()
                    self.segments[key] = segment
                    self.references[key][self.step+1:self.step+count+1] = segment
                    self.generated_until[key] = self.step+count
                self.replanning_calls += 1
        offset = self.step % self.prediction_length
        targets = torch.stack([self.segments[key][offset] if self.step < self.frame_counts[key]
                               else self.history[index, -1]
                               for index, key in enumerate(self.keys)])
        self.awaiting_observation = True
        return targets

    def observe(self, actual_state):
        if not self.awaiting_observation:
            raise RuntimeError('An actual observation must follow a requested target')
        if not torch.isfinite(actual_state).all():
            raise ValueError('Nonfinite actual post-action State358')
        self.history = append_history(self.history, actual_state)
        self.step += 1
        self.awaiting_observation = False

    def completed_references(self):
        if self.awaiting_observation or self.step < max(self.frame_counts.values()):
            raise RuntimeError('Cannot save unfinished rolling references')
        if any(self.generated_until[key] != self.frame_counts[key] for key in self.keys):
            raise RuntimeError('Missing generated future frames')
        return self.references


def load_student(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    args = payload["model_args"] if "model_args" in payload else payload["args"]
    names = ("action_dim", "obs_dim", "history_length", "next_obs_length", "dim", "layers", "heads", "dropout")
    policy = HAT(**{k:args[k] for k in names if k in args})
    if (policy.history_length, policy.next_obs_length, policy.obs_dim, policy.action_dim) != (16,1,358,69):
        raise ValueError("Student history/next/action contract changed")
    policy.load_state_dict(payload["model"], strict=True)
    return policy.to(device).eval().requires_grad_(False)
