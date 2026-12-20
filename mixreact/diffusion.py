"""Native 10-step cosine DDPM with direct prediction of normalized clean states.

Explicit 50-step construction preserves the previous checkpoint schedule.
Each schedule is built at its native resolution, without respacing or truncation.
Reverse transitions take an x0
prediction directly; they never recover x0 by dividing an epsilon residual by
sqrt(alpha_bar). Keyword-only predictions reject the former epsilon call form.
"""
import math
import torch
from torch import nn


class DDPM(nn.Module):
    def __init__(self, steps=10):
        super().__init__()
        if not isinstance(steps, int) or steps not in (10, 50):
            raise ValueError('DDPM supports native 10 steps or legacy 50 steps, without respacing')
        self.steps = steps
        s = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        cumulative = torch.cos((s + .008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=.999)
        alpha = 1 - beta
        abar = alpha.cumprod(0)
        previous = torch.cat((torch.ones(1, dtype=torch.float64), abar[:-1]))
        values = dict(beta=beta, alpha=alpha, alpha_bar=abar,
                      sqrt_alpha_bar=abar.sqrt(), sqrt_one_minus_alpha_bar=(1-abar).sqrt(),
                      posterior_variance=beta * (1-previous) / (1-abar),
                      posterior_x0=beta * previous.sqrt() / (1-abar),
                      posterior_xt=(1-previous) * alpha.sqrt() / (1-abar))
        for key, value in values.items():
            self.register_buffer(key, value.float())

    def extract(self, name, t, x):
        if t.shape != (len(x),) or t.dtype != torch.long or bool(((t < 0) | (t >= self.steps)).any()):
            raise ValueError('DDPM t must contain one integer in [0,%d] per sequence' % (self.steps-1))
        return getattr(self, name)[t].view(len(x), *([1] * (x.ndim - 1)))

    def q_sample(self, clean, t, noise):
        if clean.shape != noise.shape:
            raise ValueError('DDPM noise shape differs from the clean state sequence')
        return self.extract('sqrt_alpha_bar', t, clean) * clean + self.extract('sqrt_one_minus_alpha_bar', t, clean) * noise

    def posterior(self, noisy, t, *, predicted_clean):
        """Return q(x_{t-1} | x_t, predicted x0) in normalized state units."""
        if predicted_clean.shape != noisy.shape:
            raise ValueError('DDPM predicted clean state shape differs from the noisy state sequence')
        mean = self.extract('posterior_x0', t, noisy) * predicted_clean + self.extract('posterior_xt', t, noisy) * noisy
        return mean, self.extract('posterior_variance', t, noisy)

    def reverse_step(self, noisy, t, *, predicted_clean, noise):
        """Sample one posterior transition; t=0 returns predicted x0 exactly."""
        if noise.shape != noisy.shape:
            raise ValueError('DDPM reverse noise shape differs from the noisy state sequence')
        mean, variance = self.posterior(noisy, t, predicted_clean=predicted_clean)
        active = (t != 0).view(len(noisy), *([1] * (noisy.ndim - 1)))
        return mean + active * variance.sqrt() * noise
