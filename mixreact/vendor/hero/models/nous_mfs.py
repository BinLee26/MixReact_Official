#!/usr/bin/env python3
"""NOUS Stage-1 reproduction: Delta-Rectification Modulator and the relational margin loss.

This file is deliberately separate from ``models/intent_bottleneck.py``.  It ports
NOUS' *own* two components -- they are not part of the intent-bottleneck design and
must be ablatable independently of it:

``DeltaRectifier``
    The gated residual ``R(x) = x + g ⊙ Δ(x)``.  NOUS puts it directly on top of
    the frozen video encoder's output embeddings and *replaces* them as the
    motion transformer's condition.  Structure per the paper's Fig. 5a: the delta
    branch is ``Norm → Linear → GELU → Linear`` and the gate branch is
    ``Norm → Linear → Sigmoid`` (3 Linears total).  The paper does not give the
    hidden width; we keep it at ``dim`` (no bottleneck), which is what makes the
    module ~0.79M params at ``dim=512`` -- the same order as the 1.3M that MFS
    adds in Table VI.

``relational_margin_loss``
    Equation (3) verbatim::

        L_rmc = -log( exp(µ[cos(e, p_y) − ε])
                      / (exp(µ[cos(e, p_y) − ε]) + Σ_{j≠y} exp(µ cos(e, p_j))) )

    with µ = 30 and ε = 0.4.  Both sides are L2-normalised, so the logits are
    cosines scaled by µ and the positive logit carries an additive cosine margin.

The prototypes themselves are built by ``tools/build_prototypes.py
--label vimo --embedding-key token_embedding.weight``, which reproduces NOUS'
``compute_motion_prototypes_token_emb``: mean over a motion's first-layer token
embeddings, then mean over the class, then L2-normalise.  They are frozen
tensors, not parameters, and are not needed at inference.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeltaRectifier(nn.Module):
    """``R(x) = x + g ⊙ Δ(x)`` -- NOUS' Delta-Rectification Modulator.

    The last delta layer is zero-initialised so ``R`` starts as the exact
    identity and the correction grows from zero (the paper's stability note for
    the Stage-2 mixer, applied here for the same reason).
    """

    # ``hidden`` is not stated in the method text, but Table VI pins it down:
    # "MFS adds 1.3 M parameters".  At dim=512, hidden=512 gives 788,992 trainable
    # weights while hidden=1024 gives 1,313,792 -- only the latter matches 1.3 M,
    # so 1024 is the paper's width and is the default here.  (The faithful port in
    # code/nous_repro already used 1024; this tree previously defaulted to ``dim``
    # and therefore under-parameterised the modulator in the A/B runs.)
    def __init__(self, dim: int = 512, hidden: Optional[int] = 1024) -> None:
        super().__init__()
        hidden = int(hidden or 1024)
        self.norm = nn.LayerNorm(dim)
        self.delta = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.gate = nn.Linear(dim, dim)
        self.reset_identity()

    def reset_identity(self) -> None:
        """Force ``R`` back to the exact identity.

        Must be re-applied after any generic initialiser walks the model, since
        ``nn.Module.apply`` would overwrite the zero-init with N(0, 0.02) and the
        paper requires ``R`` to start as the identity.
        """
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + torch.sigmoid(self.gate(h)) * self.delta(h)


def relational_margin_loss(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    prototypes: torch.Tensor,
    mu: float = 30.0,
    eps: float = 0.4,
) -> Optional[torch.Tensor]:
    """NOUS Eq. (3).  ``embeddings`` ``[N,D]``, ``targets`` ``[N]`` int, ``prototypes`` ``[K,D]``.

    Returns ``None`` when no row carries a usable label so the caller can skip
    the term instead of adding a meaningless zero.
    """
    if embeddings.shape[0] == 0 or prototypes.shape[0] == 0:
        return None
    keep = targets.ge(0)
    if not bool(keep.any()):
        return None
    rows = embeddings[keep]
    labels = targets[keep]
    logits = float(mu) * (F.normalize(rows, dim=-1) @ F.normalize(prototypes, dim=-1).t())
    logits[torch.arange(rows.shape[0], device=logits.device), labels] -= float(mu) * float(eps)
    return F.cross_entropy(logits, labels)


@torch.no_grad()
def rectifier_accuracy(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    prototypes: torch.Tensor,
) -> Optional[float]:
    """Top-1 accuracy of the nearest prototype, for logging next to the loss."""
    keep = targets.ge(0)
    if embeddings.shape[0] == 0 or not bool(keep.any()) or prototypes.shape[0] == 0:
        return None
    logits = F.normalize(embeddings[keep], dim=-1) @ F.normalize(prototypes, dim=-1).t()
    return float((logits.argmax(dim=-1) == targets[keep]).float().mean())
