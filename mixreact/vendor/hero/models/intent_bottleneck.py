"""Intent bottleneck for multimodal reactive motion generation.

This module implements the design in
``README_INTENT_BOTTLENECK_DESIGN_CN.md``.  The idea is that the raw CLIP
sequences should not be handed to the token predictor directly.  Instead a
small set of learned *intent queries* first read the available modalities and
produce a compact, shared description of **what the character is supposed to
do** (``z_intent``).  Only afterwards do the local modality tokens, modulated
by that intent, reach the motion token generator.

The separation matters because the three condition channels have very
different statistics (text 768-d token sequences, AudioCLIP 1024-d pooled
vectors, TC-CLIP 16x512 video tokens).  Without a bottleneck, the token
predictor has to learn both "what to do" and "how to express it locally" in
the same cross-attention, and it can latch onto dataset-specific shortcuts.

Two invariants are enforced by construction:

* ``IntentFiLM`` is zero-initialised, so ``(1+gamma)*x + beta == x`` at step 0.
  Enabling the intent path therefore does not perturb a model that was
  pre-trained without it; the new parameters start as a no-op.
* ``z_motion`` and ``z_condition`` are projected into the same space and
  compared with a cosine / InfoNCE objective, which is what actually forces
  the bottleneck to be semantic rather than a generic feature cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Weak semantic label vocabulary.  These are derived from State358
# observations by ``tools/build_intent_weak_labels.py`` and are deliberately
# coarse: they only need to stop the intent latent from collapsing.
DIRECTION_CLASSES = ("static", "forward", "backward", "left", "right")
INTENSITY_CLASSES = ("low", "medium", "high")
HEIGHT_CLASSES = ("low", "crouch", "stand")
TURN_CLASSES = ("straight", "turning")

NUM_DIRECTION = len(DIRECTION_CLASSES)
NUM_INTENSITY = len(INTENSITY_CLASSES)
NUM_HEIGHT = len(HEIGHT_CLASSES)
NUM_TURN = len(TURN_CLASSES)
DESCRIPTOR_DIM = 6


class IntentBottleneck(nn.Module):
    """Read available modalities into ``K`` shared intent tokens.

    The queries are learned, not derived from the input, so the same ``K``
    slots are reused for every sample and every modality combination.  Keeping
    ``K`` small (4 by default) is what makes the latent a bottleneck: the
    model cannot smuggle the whole condition through it.
    """

    def __init__(
        self,
        dim: int = 512,
        num_tokens: int = 4,
        heads: int = 8,
        layers: int = 2,
        dropout: float = 0.1,
        ff_mult: int = 2,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"intent dim {dim} must be divisible by heads {heads}")
        self.dim = int(dim)
        self.num_tokens = int(num_tokens)
        # Query scale matters more than it looks.  These queries are shared by
        # every sample, so if they are initialised small (or if the residual
        # below re-adds the raw query) the constant query term outweighs the
        # sample-specific attention read-out, the LayerNorm then rescales the
        # near-constant vector back to unit scale, and the bottleneck collapses
        # to a single direction for all inputs.  Unit-scale initialisation
        # keeps the two contributions comparable.
        self.queries = nn.Parameter(torch.randn(num_tokens, dim))
        nn.init.normal_(self.queries, std=1.0)

        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=max(4 * dim, ff_mult * dim),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attn = nn.TransformerEncoder(encoder_layer, num_layers=int(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, memory: torch.Tensor, memory_valid: torch.Tensor) -> torch.Tensor:
        """``memory`` is ``[B,L,D]`` and ``memory_valid`` is ``[B,L]`` bool."""
        if memory.ndim != 3 or memory.shape[-1] != self.dim:
            raise ValueError(f"intent memory must be [B,L,{self.dim}], got {tuple(memory.shape)}")
        batch = memory.shape[0]
        if not torch.all(memory_valid.any(dim=1)):
            raise ValueError("every sample needs at least one valid condition token for intent extraction")
        query = self.queries.unsqueeze(0).expand(batch, -1, -1)
        intent, _ = self.cross_attn(
            self.cross_norm(query), memory, memory,
            key_padding_mask=~memory_valid, need_weights=False,
        )
        intent = self.self_attn(intent)
        return self.norm(intent)


class IntentFiLM(nn.Module):
    """Modulate local tokens with the intent summary.

    Zero-initialised so the module is the identity at initialisation.  This is
    what allows fine-tuning an existing (intent-free) checkpoint without any
    transient loss spike from random modulation.
    """

    def __init__(self, dim: int = 512, hidden: Optional[int] = None) -> None:
        super().__init__()
        hidden = int(hidden or dim)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, local: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(self.norm(summary)).chunk(2, dim=-1)
        return local * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class MotionIntentEncoder(nn.Module):
    """Encode a State358 **token** sequence into the shared intent space.

    The design document describes a motion-side encoder over continuous
    observations.  Working from the discrete tokens keeps the training loop
    free of a per-step VQ-VAE decode (the tokens are already the targets) while
    still providing the motion anchor that the condition encoders are pulled
    towards.  Both are projected into the same space, so swapping this for an
    observation encoder later only changes where ``z_motion`` comes from.
    """

    def __init__(
        self,
        codebook_size: int = 512,
        dim: int = 512,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
        max_positions: int = 1024,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"motion intent dim {dim} must be divisible by heads {heads}")
        self.codebook_size = int(codebook_size)
        self.pad_id = self.codebook_size + 1
        self.embedding = nn.Embedding(self.codebook_size + 2, dim)
        self.position = nn.Embedding(max_positions, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(layers))
        self.pool_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2:
            raise ValueError(f"motion ids must be [B,N], got {tuple(ids.shape)}")
        if ids.shape[1] > self.position.num_embeddings:
            raise ValueError("motion sequence exceeds motion-intent position embedding size")
        valid = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0) < lengths.view(-1, 1)
        # Guarantee at least one valid slot per row so the pooled attention is
        # never computed over an all-masked row.
        valid = valid.clone()
        empty = ~valid.any(dim=1)
        if bool(empty.any()):
            valid[empty, 0] = True
        safe = ids.clamp(0, self.codebook_size - 1).masked_fill(~valid, self.pad_id)
        x = self.embedding(safe)
        x = x + self.position(torch.arange(ids.shape[1], device=ids.device)).unsqueeze(0)
        x = self.encoder(x, src_key_padding_mask=~valid)
        query = self.pool_query.expand(ids.shape[0], -1, -1)
        pooled, _ = self.pool(query, x, x, key_padding_mask=~valid, need_weights=False)
        return self.norm(pooled[:, 0])


class SharedRectifier(nn.Module):
    """Gated residual that maps a modality summary into the prototype space.

    ``R(x) = x + g ⊙ Δ(x)`` where ``Δ`` is a two-layer MLP and ``g`` a per
    dimension sigmoid gate.  One instance is shared by text, audio and video on
    purpose: sharing forces the three rectified summaries into a single
    coordinate system, which is what lets ReactMotion and VIMO share one intent
    space even though they have no paired samples.  Per-modality rectifiers
    would instead give three mutually unrelated subspaces.

    The residual form matters because the input is already a trained encoder's
    output: the rectifier only has to learn an additive correction, not re-learn
    a representation.  ``Δ``'s last layer is zero-initialised so step 0 is the
    identity map and the surrounding model starts from its existing behaviour.
    """

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.delta = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.gate = nn.Linear(dim, dim)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + torch.sigmoid(self.gate(h)) * self.delta(h)


def prototype_margin_loss(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    prototypes: torch.Tensor,
    mu: float = 30.0,
    eps: float = 0.4,
) -> Optional[torch.Tensor]:
    """Relational margin loss against class prototypes.

    ``embeddings`` is ``[N, D]`` (one row per valid sample-modality pair),
    ``targets`` is ``[N]`` with class indices, and ``prototypes`` is ``[K, D]``.
    Both sides are L2-normalised, so the logits are scaled cosine similarities::

        logit_j = mu * cos(e, p_j)          j != y
        logit_y = mu * (cos(e, p_y) - eps)

    Subtracting the margin from the positive logit requires the correct
    prototype to be more similar by at least ``eps`` before it wins.  That is
    what makes the objective unsatisfiable by collapsing every embedding onto a
    single point: a point has no relative order to offer.

    Returns ``None`` when no row carries a usable label, so the caller can skip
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
def prototype_accuracy(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    prototypes: torch.Tensor,
) -> Optional[float]:
    """Top-1 accuracy of the nearest prototype, for logging alongside the loss."""
    keep = targets.ge(0)
    if embeddings.shape[0] == 0 or not bool(keep.any()) or prototypes.shape[0] == 0:
        return None
    logits = F.normalize(embeddings[keep], dim=-1) @ F.normalize(prototypes, dim=-1).t()
    return float((logits.argmax(dim=-1) == targets[keep]).float().mean())


@dataclass
class IntentLossWeights:
    """Relative weights of the auxiliary intent objectives."""

    motion: float = 0.5
    semantic: float = 0.1
    cross_modal: float = 0.2
    modality_align: float = 0.2
    # The alignment loss is a cosine whose global optimum is to map every input
    # to one point.  With ``motion=0.5`` that collapse incentive is ~0.45, while
    # a unit-weight hinge is only ~0.05 at the observed per-dim std, so the hinge
    # has to be weighted to compete.  Keep in sync with
    # ``--lambda_intent_regularisation``.
    regularisation: float = 1.0
    # Per-dimension standard-deviation floor for the anti-collapse hinge; see
    # :func:`variance_regularizer`.  Near the isotropic 1/sqrt(512).
    variance_gamma: float = 0.04
    contrastive_temperature: float = 0.1
    # --- prototype anchoring (see README_PROTOTYPE_ANCHORED_INTENT_CN.md) ---
    proto_direction: float = 0.1
    proto_intensity: float = 0.1
    proto_vimo: float = 0.1
    proto_mu: float = 30.0
    proto_eps: float = 0.4
    # Half-decay point of the instance-level weight ``min(1, tau / n_conditions)``.
    inst_tau: float = 5.0


@dataclass
class IntentAuxLosses:
    """Individual scalar losses, kept separate for logging/diagnosis."""

    total: torch.Tensor
    intent_motion: torch.Tensor
    semantic: torch.Tensor
    cross_modal: torch.Tensor
    regularisation: torch.Tensor = None
    modality_align: torch.Tensor = None
    proto_direction: torch.Tensor = None
    proto_intensity: torch.Tensor = None
    proto_vimo: torch.Tensor = None
    semantic_parts: dict = field(default_factory=dict)
    # Non-loss quantities that decide whether the bottleneck is doing anything:
    # a latent can drive every auxiliary loss down while still being collapsed
    # to a single point.  Averaged per epoch exactly like the losses.
    diagnostics: dict = field(default_factory=dict)

    def as_floats(self) -> dict:
        out = {
            "intent_motion": float(self.intent_motion.detach()),
            "intent_semantic": float(self.semantic.detach()),
            "intent_cross_modal": float(self.cross_modal.detach()),
        }
        if self.regularisation is not None:
            out["intent_regularisation"] = float(self.regularisation.detach())
        if self.modality_align is not None:
            out["intent_modality_align"] = float(self.modality_align.detach())
        for name, value in (("direction", self.proto_direction),
                            ("intensity", self.proto_intensity),
                            ("vimo", self.proto_vimo)):
            if value is not None:
                out[f"intent_proto/{name}"] = float(value.detach())
        for key, value in self.semantic_parts.items():
            out[f"intent_semantic/{key}"] = float(value.detach())
        for key, value in self.diagnostics.items():
            out[f"intent/{key}"] = float(value.detach()) if torch.is_tensor(value) else float(value)
        return out


class IntentSemanticHeads(nn.Module):
    """Weak-label heads shared by the condition and motion intent vectors.

    Sharing one head set across both sides is deliberate: it is the mechanism
    that pushes ``z_text``/``z_audio``/``z_video`` and ``z_motion`` into a
    common coordinate system instead of two disjoint ones.
    """

    def __init__(self, dim: int = 512, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.direction = nn.Linear(hidden, NUM_DIRECTION)
        self.intensity = nn.Linear(hidden, NUM_INTENSITY)
        self.height = nn.Linear(hidden, NUM_HEIGHT)
        self.turn = nn.Linear(hidden, NUM_TURN)
        self.descriptor = nn.Linear(hidden, DESCRIPTOR_DIM)

    def forward(self, summary: torch.Tensor) -> dict:
        hidden = self.trunk(summary)
        return {
            "direction": self.direction(hidden),
            "intensity": self.intensity(hidden),
            "height": self.height(hidden),
            "turn": self.turn(hidden),
            "descriptor": self.descriptor(hidden),
        }


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE between matched rows of ``a`` and ``b``."""
    if a.shape[0] < 2:
        return a.new_zeros(())
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    logits = a @ b.t() / max(float(temperature), 1e-4)
    target = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def multi_positive_info_nce(
    a: torch.Tensor,
    b: torch.Tensor,
    groups: Optional[torch.Tensor] = None,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric InfoNCE where every same-group row counts as a positive.

    This matters because our manifests are *many conditions per motion*: a
    single ReactMotion listener motion is driven by dozens of different
    speaker transcripts.  Treating the other rows of the same motion as
    negatives actively teaches the encoder to separate identical motions, and
    in practice the loss then sits at ``log(batch)`` forever instead of
    decreasing.  Grouping turns those into additional positives.

    ``groups[i] == groups[j]`` (and ``i != j``) marks a positive pair.  When
    ``groups`` is ``None`` every row is its own group, which reduces exactly to
    :func:`info_nce` and keeps a single implementation for both cases.

    Returns ``0`` when the batch collapses to a single group.  With one group
    every pair is a positive, so the objective is minimised by a *uniform*
    softmax -- it would push all similarities towards equality and fight the
    variance regulariser instead of providing contrastive signal.
    """
    n = a.shape[0]
    if n < 2:
        return a.new_zeros(())
    if groups is not None and int(groups.view(-1).unique().numel()) < 2:
        return a.new_zeros(())
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    scale = max(float(temperature), 1e-4)
    logits = a @ b.t() / scale

    if groups is None:
        positive = torch.eye(n, dtype=torch.bool, device=a.device)
    else:
        groups = groups.view(-1)
        positive = groups.unsqueeze(0).eq(groups.unsqueeze(1))
        # A row always contains at least itself, so no row is left without a
        # positive; keeping the diagonal avoids an all-masked log-softmax.
        positive = positive | torch.eye(n, dtype=torch.bool, device=a.device)

    def direction(logit: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(logit, dim=1)
        # Mean over the positives of each anchor (standard multi-positive
        # InfoNCE), skipping rows whose mask is empty.
        counts = mask.sum(dim=1).clamp_min(1)
        return -((log_prob * mask.to(log_prob.dtype)).sum(dim=1) / counts).mean()

    forward = direction(logits, positive)
    backward = direction(logits.t(), positive.t())
    return 0.5 * (forward + backward)


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()


def variance_regularizer(x: torch.Tensor, gamma: float = 0.035) -> torch.Tensor:
    """VICReg-style hinge that forbids the representation from collapsing.

    A pure ``1 - cos(z_condition, z_motion)`` objective has a trivial global
    optimum: map every input to the same vector and the distance is exactly
    zero.  That is not hypothetical here -- with a random initialisation the
    condition branch did collapse (mean pairwise cosine 0.9976) and the
    contrastive term then sat at ``log(batch)`` forever, because a constant
    anchor produces a uniform softmax.

    This term measures the per-dimension standard deviation *across the batch*
    on L2-normalised vectors and penalises any dimension falling below
    ``gamma``.  A collapsed batch has zero spread in every dimension and is
    penalised; a batch that uses its dimensions is not.

    ``gamma`` is set near the isotropic expectation ``1/sqrt(D) = 0.0442`` for
    ``D=512``.  The earlier default of ``0.02`` let the latent lose more than
    half of its per-dimension spread before the hinge fired at all, which is
    consistent with the measured ``per_dim_std`` of 0.014 at epoch 10 of the
    first run.  Collapse also matters downstream: the design document's linear
    probe (section 8) cannot recover direction from a narrow cone.
    """
    if x.shape[0] < 2:
        return x.new_zeros(())
    x = F.normalize(x, dim=-1)
    std = torch.sqrt(x.var(dim=0) + 1e-6)
    return F.relu(float(gamma) - std).mean()


def semantic_losses(
    logits: dict,
    weak: dict,
    mask: Optional[torch.Tensor] = None,
    descriptor_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict]:
    """Cross-entropy (+ descriptor MSE) against the weak motion labels.

    ``weak`` holds ``direction``/``intensity``/``height``/``turn`` class ids of
    shape ``[B]`` and an optional ``descriptor`` of shape ``[B,DESCRIPTOR_DIM]``.
    ``mask`` selects the rows that actually carry labels.

    The mask is not optional in practice.  A row outside the weak-label table
    still has a zero-filled ``descriptor`` slot in the collated batch, and
    without the mask the MSE term silently trains it towards the zero vector --
    a wrong, constant target that is indistinguishable from a legitimate one.
    Class labels happen to survive because ``target.ge(0)`` filters their
    ``-1`` padding, which is exactly why the descriptor bug could hide.
    """
    parts: dict = {}
    total = logits["direction"].new_zeros(())
    for key, weight in (("direction", 1.0), ("intensity", 0.5), ("height", 0.5), ("turn", 0.5)):
        target = weak.get(key)
        if target is None:
            continue
        keep = target.ge(0)
        if mask is not None:
            keep = keep & mask
        if not bool(keep.any()):
            continue
        loss = F.cross_entropy(logits[key][keep], target[keep])
        total = total + weight * loss
        parts[key] = loss
    descriptor = weak.get("descriptor")
    if descriptor is not None:
        keep = torch.ones(descriptor.shape[0], dtype=torch.bool, device=descriptor.device)
        if mask is not None:
            keep = keep & mask
        if descriptor_mask is not None:
            keep = keep & descriptor_mask
        if bool(keep.any()):
            loss = F.mse_loss(logits["descriptor"][keep], descriptor[keep])
            total = total + loss
            parts["descriptor"] = loss
    return total, parts
