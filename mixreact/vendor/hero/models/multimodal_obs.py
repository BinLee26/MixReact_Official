"""HERO extension for text/audio/video-conditioned State358 observations.

The original HERO video path is intentionally left untouched.  This module
adds a separate token transformer whose targets are the single-codebook
StateVQVAE tokens used by ReactMotion (decoded observations have 358 dims).
Each sample carries an explicit branch:

* ``reactmotion``: text/audio memory is active and video memory is zeros;
* ``vimo``: video memory is active and text/audio memory are zeros.

The zero memories are deliberate model inputs, not missing-data fallbacks.
This makes the two training distributions share the decoder while keeping
their conditioning channels disjoint.
"""

from __future__ import annotations

import dataclasses

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.nous_mfs import DeltaRectifier, rectifier_accuracy, relational_margin_loss  # noqa: E402
from models.intent_bottleneck import (
    IntentBottleneck,
    IntentFiLM,
    IntentAuxLosses,
    IntentLossWeights,
    IntentSemanticHeads,
    MotionIntentEncoder,
    SharedRectifier,
    info_nce,
    multi_positive_info_nce,
    cosine_distance,
    prototype_accuracy,
    prototype_margin_loss,
    semantic_losses,
    variance_regularizer,
)


@dataclass
class ConditionBundle:
    """Already padded condition tensors consumed by :class:`ObsTokenTransformer`."""

    text_ids: torch.Tensor       # [B, Lt], long; padding is masked by text_mask
    text_mask: torch.Tensor      # [B, Lt], bool, True for valid tokens
    audio_ids: torch.Tensor      # [B, La], long, -1 means padding
    audio_levels: torch.Tensor   # [B, La], long
    video_memory: torch.Tensor   # [B, Lv, 512], float
    branch: torch.Tensor         # [B], 0=reactmotion, 1=vimo
    # Continuous frozen-encoder features.  When present, these take
    # precedence over the legacy token-id fields above.
    text_features: Optional[torch.Tensor] = None       # [B, Lt, 768]
    audio_features: Optional[torch.Tensor] = None      # [B, La, D_audio] (AudioCLIP=1024)
    text_feature_mask: Optional[torch.Tensor] = None   # [B, Lt], bool
    audio_feature_mask: Optional[torch.Tensor] = None  # [B, La], bool
    video_feature_mask: Optional[torch.Tensor] = None  # [B, Lv], bool
    modality_mask: Optional[torch.Tensor] = None       # [B, 3], bool: text/audio/video


class CrossAttentionBlock(nn.Module):
    """Pre-norm self/cross attention block with batch-first tensors."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        hidden = 4 * dim
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.self_norm(x)
        x = x + self.self_attn(q, q, q, need_weights=False)[0]
        q = self.cross_norm(x)
        x = x + self.cross_attn(q, memory, memory, key_padding_mask=memory_padding_mask, need_weights=False)[0]
        return x + self.ff(self.ff_norm(x))


class TextAudioConditionEncoder(nn.Module):
    """Embeds text/audio/video conditions into one cross-attention memory.

    Text token IDs are compatible with a T5 tokenizer (default vocabulary
    size 49,002). Audio uses discrete Mimi IDs; the level embedding preserves
    the codebook level when more than the base level is supplied. Emotion is
    intentionally outside this model's condition contract.
    """

    def __init__(
        self,
        cond_dim: int = 512,
        text_vocab_size: int = 49002,
        audio_vocab_size: int = 2048,
        audio_levels: int = 8,
        video_dim: int = 512,
        text_feature_dim: int = 768,
        audio_feature_dim: int = 1024,
        heads: int = 8,
        dropout: float = 0.1,
        max_positions: int = 1024,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.text_embedding = nn.Embedding(text_vocab_size, cond_dim)
        self.audio_embedding = nn.Embedding(audio_vocab_size + 1, cond_dim, padding_idx=audio_vocab_size)
        self.audio_level_embedding = nn.Embedding(audio_levels, cond_dim)
        self.text_position = nn.Embedding(max_positions, cond_dim)
        self.audio_position = nn.Embedding(max_positions, cond_dim)
        self.video_position = nn.Embedding(max_positions, cond_dim)
        self.video_projection = nn.Linear(video_dim, cond_dim)
        self.text_feature_dim = int(text_feature_dim)
        self.audio_feature_dim = int(audio_feature_dim)
        self.text_feature_projection = nn.Linear(self.text_feature_dim, cond_dim)
        self.audio_feature_projection = nn.Linear(self.audio_feature_dim, cond_dim)
        self.text_norm = nn.LayerNorm(cond_dim)
        self.audio_norm = nn.LayerNorm(cond_dim)
        self.video_norm = nn.LayerNorm(cond_dim)
        self.modality_embedding = nn.Embedding(3, cond_dim)  # text, audio, video
        self.dropout = nn.Dropout(dropout)

    def _positions(self, length: int, batch: int, device: torch.device, table: nn.Embedding) -> torch.Tensor:
        if length > table.num_embeddings:
            raise ValueError(f"condition length {length} exceeds max_positions={table.num_embeddings}")
        return table(torch.arange(length, device=device)).unsqueeze(0).expand(batch, -1, -1)

    def encode_parts(self, bundle: ConditionBundle) -> dict:
        """Encode each modality separately and report which rows actually use it.

        ``forward`` concatenates these into one memory, but the intent path
        needs them apart: cross-modal alignment must compare a *text* intent
        with an *audio* intent, and those live on different rows of the batch
        because training applies a strict one-of modality dropout.  Returning a
        dict keeps that access pattern explicit instead of re-deriving slices
        from the concatenated memory (which would silently break whenever the
        modality lengths change).

        Validity already includes the branch mask, so a VIMO row reports
        ``text_valid`` and ``audio_valid`` as all-False and vice versa.  The
        token tensors themselves are *not* zeroed here; ``forward`` applies the
        branch multiplication when building the memory.
        """
        text_ids, text_mask = bundle.text_ids, bundle.text_mask.bool()
        audio_ids, audio_levels = bundle.audio_ids, bundle.audio_levels
        video = bundle.video_memory
        branch = bundle.branch.to(text_ids.device).long().view(-1)
        bsz = text_ids.shape[0]
        if branch.shape[0] != bsz or video.shape[0] != bsz:
            raise ValueError("all condition tensors must have the same batch size")
        if audio_ids.shape != audio_levels.shape:
            raise ValueError("audio_ids and audio_levels must have identical shapes")
        if video.ndim != 3 or video.shape[-1] != 512:
            raise ValueError(f"video_memory must be [B,L,512], got {tuple(video.shape)}")

        # New continuous path: frozen CLIP sequence features.  The old ID path
        # remains available for loading legacy checkpoints/manifests.
        if bundle.text_features is not None:
            if bundle.text_features.ndim != 3 or bundle.text_features.shape[0] != bsz or bundle.text_features.shape[-1] != self.text_feature_dim:
                raise ValueError(f"text_features must be [B,L,{self.text_feature_dim}], got {tuple(bundle.text_features.shape)}")
            text = self.text_feature_projection(bundle.text_features.to(dtype=self.text_feature_projection.weight.dtype))
            text_mask = bundle.text_feature_mask
            if text_mask is None:
                text_mask = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
            else:
                text_mask = text_mask.bool()
        else:
            text = self.text_embedding(text_ids.clamp_min(0))
            text_mask = text_mask.bool()
        text = self.text_norm(text + self._positions(text.shape[1], bsz, text.device, self.text_position))
        text = text + self.modality_embedding.weight[0].view(1, 1, -1)

        # -1 is the public padding convention; map it to the embedding pad row.
        if bundle.audio_features is not None:
            if bundle.audio_features.ndim != 3 or bundle.audio_features.shape[0] != bsz or bundle.audio_features.shape[-1] != self.audio_feature_dim:
                raise ValueError(f"audio_features must be [B,L,{self.audio_feature_dim}], got {tuple(bundle.audio_features.shape)}")
            audio = self.audio_feature_projection(bundle.audio_features.to(dtype=self.audio_feature_projection.weight.dtype))
            audio_valid = bundle.audio_feature_mask
            if audio_valid is None:
                audio_valid = torch.ones(audio.shape[:2], dtype=torch.bool, device=audio.device)
            else:
                audio_valid = audio_valid.bool()
        else:
            audio_lookup = audio_ids.masked_fill(audio_ids < 0, self.audio_embedding.padding_idx)
            audio = self.audio_embedding(audio_lookup)
            audio = audio + self.audio_level_embedding(audio_levels.clamp(0, self.audio_level_embedding.num_embeddings - 1))
            audio_valid = audio_ids.ge(0)
        audio = self.audio_norm(audio + self._positions(audio.shape[1], bsz, audio.device, self.audio_position))
        audio = audio + self.modality_embedding.weight[1].view(1, 1, -1)

        video = self.video_norm(self.video_projection(video) + self._positions(video.shape[1], bsz, video.device, self.video_position))
        video = video + self.modality_embedding.weight[2].view(1, 1, -1)

        # Branch isolation: ReactMotion sees exactly zero video memory; VIMO
        # sees exactly zero text/audio memory.  Masks also prevent zero rows
        # from becoming valid attention keys.
        react = branch.eq(0).view(bsz, 1, 1)
        vimo = branch.eq(1).view(bsz, 1, 1)
        if not torch.all(react | vimo):
            raise ValueError("branch must contain only 0 (reactmotion) or 1 (vimo)")
        if bundle.video_feature_mask is None:
            video_valid = torch.ones(video.shape[:2], dtype=torch.bool, device=video.device)
        else:
            video_valid = bundle.video_feature_mask.bool()
        # Validity *before* the training-time modality choice is applied.  The
        # text<->audio objective needs both channels of the same sample, and
        # ``_collate`` deliberately exposes only one of them per row, so the
        # intent path has to be able to ask for the other one explicitly.
        text_valid_forced = text_mask.bool() & react.squeeze(-1)
        audio_valid_forced = audio_valid & react.squeeze(-1)
        if bundle.modality_mask is not None:
            mm = bundle.modality_mask.bool()
            if mm.shape != (bsz, 3):
                raise ValueError(f"modality_mask must be [B,3], got {tuple(mm.shape)}")
            text_valid = text_mask & mm[:, 0:1]
            audio_valid = audio_valid & mm[:, 1:2]
            video_valid = video_valid & mm[:, 2:3]
        text_valid = text_valid & react.squeeze(-1)
        audio_valid = audio_valid & react.squeeze(-1)
        video_valid = video_valid & vimo.squeeze(-1)
        return {
            "text": text, "text_valid": text_valid,
            "audio": audio, "audio_valid": audio_valid,
            "video": video, "video_valid": video_valid,
            "text_valid_forced": text_valid_forced,
            "audio_valid_forced": audio_valid_forced,
            "branch": branch,
        }

    def memory_from_parts(self, parts: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenated condition memory **without** dropout, from encoded parts.

        The intent bottleneck and every auxiliary intent objective read this
        tensor.  They must not read the dropped-out version: a stochastic input
        lets the alignment objective be satisfied by a shortcut that exists only
        while the noise is present, and that shortcut disappears at inference.
        Dropout is applied later, and only to the tensor the token predictor
        consumes, by :meth:`ObsTokenTransformer._apply_intent`.
        """
        react = parts["branch"].eq(0).view(-1, 1, 1)
        vimo = parts["branch"].eq(1).view(-1, 1, 1)
        text = parts["text"] * react
        audio = parts["audio"] * react
        video = parts["video"] * vimo
        memory = torch.cat([text, audio, video], dim=1)
        valid = torch.cat([parts["text_valid"], parts["audio_valid"], parts["video_valid"]], dim=1)
        if not torch.all(valid.any(dim=1)):
            raise ValueError("each sample must expose at least one valid condition modality")
        return memory, ~valid

    def encode_memory(self, bundle: ConditionBundle) -> tuple[torch.Tensor, torch.Tensor]:
        return self.memory_from_parts(self.encode_parts(bundle))

    def modality_summaries(self, parts: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-modality masked-mean summaries: ``(summaries, exposed, available)``.

        ``summaries`` is ``[B, 3, D]`` ordered text / audio / video.  ``exposed``
        marks the modalities that actually reach the generator this step (they
        follow the training-time modality dropout); ``available`` marks the
        modalities whose features exist for the row regardless of that dropout
        (it follows the ``*_valid_forced`` masks, so a VIMO row reports
        text/audio as unavailable).

        Both masks are needed.  The shared summary that drives FiLM must
        aggregate exactly what the generator consumes, while the prototype
        objectives can additionally read whichever modality the row carries.
        """
        summaries, exposed, available = [], [], []
        for name, forced_key in (("text", "text_valid_forced"),
                                 ("audio", "audio_valid_forced"),
                                 ("video", "video_valid")):
            x = parts[name]
            forced = parts[forced_key]
            weight = forced.to(x.dtype).unsqueeze(-1)
            summaries.append((x * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0))
            exposed.append(parts[f"{name}_valid"].any(dim=1))
            available.append(forced.any(dim=1))
        return (torch.stack(summaries, dim=1),
                torch.stack(exposed, dim=1),
                torch.stack(available, dim=1))

    def forward(self, bundle: ConditionBundle) -> tuple[torch.Tensor, torch.Tensor]:
        memory, padding = self.encode_memory(bundle)
        return self.dropout(memory), padding


class ObsTokenTransformer(nn.Module):
    """HERO-style masked token model for a single State358 codebook.

    When ``use_intent=True`` an :class:`IntentBottleneck` is inserted between
    the condition encoder and the token blocks.  It produces ``K`` shared
    intent tokens that are (a) prepended to the condition memory as an *intent
    prefix* and (b) used to FiLM-modulate the local modality tokens.  The
    bottleneck therefore supplies "what to do" while the original CLIP tokens
    keep supplying "when and how", exactly as designed in
    ``README_INTENT_BOTTLENECK_DESIGN_CN.md``.

    ``use_intent`` defaults to ``False`` and the intent modules are only
    constructed when it is set, so the parameter set of an intent-free model is
    unchanged and existing checkpoints keep loading bit-for-bit.
    """

    def __init__(
        self,
        codebook_size: int = 512,
        code_dim: int = 512,
        latent_dim: int = 384,
        layers: int = 6,
        heads: int = 6,
        dropout: float = 0.2,
        cond_dim: int = 512,
        text_vocab_size: int = 49002,
        audio_vocab_size: int = 2048,
        use_intent: bool = False,
        num_intent_tokens: int = 4,
        intent_layers: int = 2,
        intent_heads: int = 8,
        intent_latent_dim: int = 512,
        intent_semantic_hidden: int = 256,
        intent_gate_warmup_steps: int = 0,
        intent_dropout: float = 0.0,
        intent_only_prob: float = 0.0,
        prototype_mu: float = 30.0,
        prototype_eps: float = 0.4,
        use_mfs: bool = False,
        use_video_global: bool = False,
        cond_drop_prob: float = 0.0,
        mfs_mu: float = 30.0,
        mfs_eps: float = 0.4,
        mfs_hidden: int = 1024,
    ) -> None:
        super().__init__()
        if latent_dim % heads:
            raise ValueError("latent_dim must be divisible by heads")
        self.codebook_size = int(codebook_size)
        self.mask_id = self.codebook_size
        self.pad_id = self.codebook_size + 1
        self.use_intent = bool(use_intent)
        self.cond_dim = int(cond_dim)
        self.num_intent_tokens = int(num_intent_tokens)
        self.token_embedding = nn.Embedding(self.codebook_size + 2, code_dim)
        self.token_projection = nn.Linear(code_dim, latent_dim)
        self.position_embedding = nn.Embedding(1024, latent_dim)
        self.condition = TextAudioConditionEncoder(
            cond_dim=cond_dim, text_vocab_size=text_vocab_size,
            audio_vocab_size=audio_vocab_size, heads=max(1, min(heads, cond_dim // 64)),
            dropout=dropout,
        )
        self.memory_projection = nn.Linear(cond_dim, latent_dim)
        self.blocks = nn.ModuleList(CrossAttentionBlock(latent_dim, heads, dropout) for _ in range(layers))
        self.final_norm = nn.LayerNorm(latent_dim)
        self.output = nn.Linear(latent_dim, self.codebook_size)

        # --- intent path (disabled by default) ---
        self.intent: Optional[IntentBottleneck] = None
        self.intent_film: Optional[IntentFiLM] = None
        self.intent_heads: Optional[IntentSemanticHeads] = None
        self.motion_intent: Optional[MotionIntentEncoder] = None
        self.intent_latent_dim = int(intent_latent_dim)
        # Dropout *inside* the intent modules.  Defaults to 0 on purpose.  The
        # auxiliary intent objectives are the only thing that gives the latent
        # meaning, and they must constrain the same deterministic function that
        # inference runs.  With the encoder's dropout left on, the previous run
        # satisfied ``cos(z_cond, z_motion)`` purely through the noise: eval
        # 0.009 vs train 0.880, with the latent collapsing to isotropic noise at
        # inference.  Regularisation still comes from ``dropout`` on the
        # condition memory and the token blocks, which is where it belongs.
        self.intent_dropout = float(intent_dropout)
        # Probability of masking every local condition token for a training step.
        # See :meth:`_apply_intent`.
        self.intent_only_prob = float(intent_only_prob)
        self.last_intent_only = False
        self.prototype_mu = float(prototype_mu)
        self.prototype_eps = float(prototype_eps)
        # --- NOUS Stage-1: Delta-Rectification Modulator -------------------
        # ``R`` sits on the frozen encoder's output, before any projection, and
        # its output replaces the raw features as the motion transformer's
        # condition (README_NOUS_REPRODUCTION_CN.md section 4).
        self.use_mfs = bool(use_mfs)
        # NOUS' deployed pipeline passes BOTH the pooled encoder output (the
        # condition) and the per-frame sequence (the cross-attention memory):
        #   model.generate(at_features_mean, ..., memory=at_features)
        # This flag prepends the pooled vector as one extra video token, so the
        # single condition memory carries both roles.
        self.use_video_global = bool(use_video_global)
        self.cond_drop_prob = float(cond_drop_prob)
        self.mfs_mu = float(mfs_mu)
        self.mfs_eps = float(mfs_eps)
        # Paper Table VI ("MFS adds 1.3 M parameters") pins this at 1024 for
        # dim=512; see models/nous_mfs.py.
        self.mfs_hidden = int(mfs_hidden)
        if self.use_mfs and not self.use_video_global:
            raise ValueError(
                "use_mfs requires use_video_global: the rectified pooled video "
                "embedding must be consumed by the token transformer"
            )
        if self.use_mfs:
            self.video_rectifier = DeltaRectifier(dim=cond_dim, hidden=self.mfs_hidden)
            self.register_buffer("mfs_prototypes", torch.zeros(0, cond_dim), persistent=False)

        if self.use_intent:
            self.intent_gate_warmup_steps = int(intent_gate_warmup_steps)
            # Persistent step counter: a schedule that is not checkpointed would
            # silently reset to 0 (prefix fully masked) at every evaluation.
            self.register_buffer("intent_gate_step", torch.zeros((), dtype=torch.long))
            self.intent = IntentBottleneck(
                dim=cond_dim, num_tokens=num_intent_tokens,
                heads=intent_heads, layers=intent_layers, dropout=self.intent_dropout,
            )
            # FiLM is zero-initialised, so it starts as an exact no-op.
            self.intent_film = IntentFiLM(dim=cond_dim)
            # Shared gated residual that carries the modality summaries into the
            # prototype space; one instance for all three modalities.
            self.intent_rectifier = SharedRectifier(dim=cond_dim)
            self.intent_heads = IntentSemanticHeads(
                dim=self.intent_latent_dim, hidden=intent_semantic_hidden,
                dropout=self.intent_dropout,
            )
            self.motion_intent = MotionIntentEncoder(
                codebook_size=codebook_size, dim=self.intent_latent_dim,
                layers=intent_layers, heads=intent_heads, dropout=self.intent_dropout,
            )
            # Prototype tables, filled by ``set_prototypes`` before training.
            # Registered as buffers so DDP moves and broadcasts them, and named
            # with the ``intent`` prefix so checkpoint loading tolerates their
            # absence in an intent-free state dict.
            # ``persistent=False``: the prototype tables are training-time
            # anchors that the trainer rebuilds from disk on every start, so
            # they do not belong in the state dict.  Keeping them out also
            # avoids a shape clash when an inference build (zero-row
            # placeholders) loads a checkpoint whose tables have real classes.
            for name in ("intent_proto_direction", "intent_proto_intensity", "intent_proto_vimo"):
                self.register_buffer(name, torch.zeros(0, cond_dim), persistent=False)
            # Project the bottleneck output into the semantic space used both
            # by the weak-label heads and by the condition<->motion alignment.
            self.condition_intent_projection = nn.Sequential(
                nn.LayerNorm(cond_dim), nn.Linear(cond_dim, self.intent_latent_dim),
            )

    def _token_input(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2:
            raise ValueError(f"motion token ids must be [B,N], got {tuple(ids.shape)}")
        if ids.shape[1] > self.position_embedding.num_embeddings:
            raise ValueError("motion token sequence exceeds position embedding size")
        x = self.token_projection(self.token_embedding(ids))
        pos = self.position_embedding(torch.arange(ids.shape[1], device=ids.device)).unsqueeze(0)
        return x + pos

    def set_mfs_prototypes(self, prototypes: torch.Tensor) -> None:
        """Install the frozen NOUS prototypes built from the base transformer."""
        table = prototypes.detach().float()
        if table.ndim != 2 or table.shape[1] != self.condition.video_norm.normalized_shape[0]:
            raise ValueError(f"mfs prototypes must be [K,D], got {tuple(table.shape)}")
        reference = self.video_rectifier.delta[0].weight
        self.mfs_prototypes = F.normalize(table, dim=-1).to(reference.device)

    def video_global_condition(self, bundle: ConditionBundle) -> tuple[torch.Tensor, torch.Tensor]:
        """``(e, valid)``: the frozen encoder's pooled output, optionally rectified.

        NOUS' ``Enc_v`` returns two things -- ``at_features_mean`` (the temporal
        mean of the last-layer CLS tokens) and ``at_features`` (the per-frame
        sequence).  ``e_i`` in the paper's Eq. (3) is a single vector, and the
        released call site passes the mean as the condition, so the modulator is
        applied to the **mean**, not to the per-frame sequence::

            e_i  = mean_t Enc_v(v_i)_t          # what TCCLIP_VE returns first
            e'_i = R(e_i)                        # NOUS Eq. (2)

        Our stored ``video_features_path`` files are exactly ``at_features``, so
        ``e_i`` is their masked frame-mean and no re-extraction is needed.
        """
        raw = bundle.video_memory
        mask = bundle.video_feature_mask
        if mask is None:
            mask = torch.ones(raw.shape[:2], dtype=torch.bool, device=raw.device)
        mask = mask.bool()
        pooled = (raw * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        valid = mask.any(dim=1) & bundle.branch.to(raw.device).long().eq(1)
        if self.use_mfs:
            pooled = self.video_rectifier(pooled)
        return pooled, valid

    def _conditioned_bundle(self, bundle: ConditionBundle) -> ConditionBundle:
        """Insert ``e'_i`` as a global video token ahead of the per-frame memory.

        Without ``use_video_global`` the video slot stays the raw per-frame
        sequence, which is what every earlier run in this repo used.
        """
        if not self.use_video_global:
            return bundle
        pooled, valid = self.video_global_condition(bundle)
        mask = bundle.video_feature_mask
        if mask is None:
            mask = torch.ones(bundle.video_memory.shape[:2], dtype=torch.bool,
                              device=bundle.video_memory.device)
        mask = mask.bool()
        # The global token is valid exactly when the row is a VIMO row with a
        # video condition; ReactMotion rows would otherwise leak a pooled vector
        # built from the zero-padded video slot.
        head = (valid & mask.any(dim=1)).unsqueeze(1)
        return dataclasses.replace(
            bundle,
            video_memory=torch.cat([pooled.unsqueeze(1), bundle.video_memory], dim=1),
            video_feature_mask=torch.cat([head, mask], dim=1),
        )

    def _null_out_condition(
        self, memory: torch.Tensor, dropped: torch.Tensor,
    ) -> torch.Tensor:
        """Zero the condition features of the dropped rows.

        The padding mask is deliberately left alone.  NOUS trains with
        ``cond_drop_prob`` for classifier-free guidance, and the null branch must
        still present *valid* (zero) keys: an all-True ``key_padding_mask`` makes
        ``softmax`` run over an all ``-inf`` row and yields NaN.  The model's own
        ``memory_projection`` bias then turns the zeros into a learned null
        embedding, and the identical construction is used for the CFG uncond pass
        at inference.
        """
        return memory * (~dropped).view(-1, 1, 1).to(memory.dtype)

    def forward(
        self,
        ids: torch.Tensor,
        motion_lengths: torch.Tensor,
        bundle: ConditionBundle,
        force_drop_condition: bool = False,
    ) -> torch.Tensor:
        # ``encode_parts`` is computed once and reused: the memory, the modality
        # summaries and the prototype objectives all read the same encoding.
        bundle = self._conditioned_bundle(bundle)
        parts = self.condition.encode_parts(bundle)
        memory, memory_padding = self.condition.memory_from_parts(parts)
        if force_drop_condition or (self.training and self.cond_drop_prob > 0.0):
            if force_drop_condition:
                dropped = torch.ones(memory.shape[0], dtype=torch.bool, device=memory.device)
            else:
                dropped = torch.rand(memory.shape[0], device=memory.device) < self.cond_drop_prob
            memory = self._null_out_condition(memory, dropped)
            self.last_condition_dropped = float(dropped.float().mean())
        else:
            self.last_condition_dropped = 0.0
        if self.intent is None:
            memory = self.condition.dropout(memory)
        else:
            tilde, exposed, _available = self.rectified_summaries(parts)
            memory, memory_padding = self._apply_intent(
                memory, memory_padding, self._aggregate_summary(tilde, exposed),
            )
        memory = self.memory_projection(memory)
        x = self._token_input(ids)
        padding = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0) >= motion_lengths.view(-1, 1)
        for block in self.blocks:
            x = block(x, memory, memory_padding)
        logits = self.output(self.final_norm(x)).transpose(1, 2)
        logits = logits.masked_fill(padding.unsqueeze(1), 0.0)
        return logits

    def intent_gate_scale(self) -> float:
        """Warm-up ramp on the intent prefix.

        Returns ``1.0`` when no warm-up is configured.  The prefix strength is a
        deterministic schedule rather than a learned scalar: a learnable gate
        gives the token predictor an exit, and measured over a 500-epoch run the
        gate opened to 0.76 during warm-up and then decayed to 0.15 as the token
        loss learned to live without the prefix.
        """
        if self.intent is None or self.intent_gate_warmup_steps <= 0:
            return 1.0
        step = float(self.intent_gate_step.item())
        return min(1.0, step / float(self.intent_gate_warmup_steps))

    def effective_intent_gate(self) -> float:
        """The scalar the intent prefix is actually multiplied by."""
        return 0.0 if self.intent is None else self.intent_gate_scale()

    @torch.no_grad()
    def set_intent_gate_step(self, step: int) -> None:
        """Advance the warm-up schedule.

        Called by the trainer once per optimizer step.  It is a buffer (not a
        parameter) so the value travels with the checkpoint: every evaluation
        or rollout then reproduces the prefix strength the training run ended
        with instead of silently evaluating a masked-out prefix.
        """
        if self.intent is None:
            return
        self.intent_gate_step.fill_(int(step))

    @torch.no_grad()
    def set_prototypes(
        self,
        direction: Optional[torch.Tensor] = None,
        intensity: Optional[torch.Tensor] = None,
        vimo: Optional[torch.Tensor] = None,
    ) -> None:
        """Install the prototype tables produced by ``tools/build_prototypes.py``."""
        # Follow the module's device: callers load the tables from disk after
        # the model has already been moved, and a CPU buffer would break the
        # cosine against the GPU embeddings.
        reference = self.token_embedding.weight
        for name, table in (("intent_proto_direction", direction),
                            ("intent_proto_intensity", intensity),
                            ("intent_proto_vimo", vimo)):
            if table is None:
                continue
            table = table.detach().float()
            if table.ndim != 2 or table.shape[1] != self.cond_dim:
                raise ValueError(f"{name} must be [K,{self.cond_dim}], got {tuple(table.shape)}")
            setattr(self, name, torch.nn.functional.normalize(table, dim=-1).to(reference.device))

    def rectified_summaries(
        self, parts: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(tilde, exposed, available)`` for the three modality summaries.

        ``tilde`` is ``[B,3,D]`` in the prototype space, produced by the shared
        rectifier.  ``exposed`` follows the training-time modality dropout and
        drives the FiLM summary; ``available`` follows the ``*_valid_forced``
        masks and drives the prototype objectives.
        """
        summaries, exposed, available = self.condition.modality_summaries(parts)
        return self.intent_rectifier(summaries), exposed, available

    @staticmethod
    def _aggregate_summary(tilde: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Validity-weighted mean over the modality axis of ``[B,3,D]``."""
        weight = valid.to(tilde.dtype).unsqueeze(-1)
        return (tilde * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)

    def _apply_intent(
        self, memory: torch.Tensor, memory_padding: torch.Tensor, summary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse the intent bottleneck into the condition memory.

        ``memory`` must be the *pre-dropout* tensor from
        :meth:`TextAudioConditionEncoder.encode_memory`, and ``summary`` the
        rectified shared semantics produced by :meth:`rectified_summaries`.  The
        FiLM input and the quantity supervised by the prototype objectives are
        therefore the same tensor, so the objective constrains exactly what the
        generator consumes.

        With probability ``intent_only_prob`` every local token is masked for
        this step, leaving the prefix as the only available condition.  The
        token loss then has to be satisfied through the intent, which is what
        keeps the prefix load-bearing instead of decorative.
        """
        if self.intent is None:
            return self.condition.dropout(memory), memory_padding
        valid = ~memory_padding
        intent = self.intent(memory, valid)
        local = self.intent_film(memory, summary)
        local = self.condition.dropout(local)
        intent_only = self.training and self.intent_only_prob > 0.0 \
            and float(torch.rand(()).item()) < self.intent_only_prob
        # Exposed so the trainer can report the token CE of intent-only steps
        # separately: it is the direct measure of "can the model generate from
        # the intent alone".
        self.last_intent_only = bool(intent_only)
        if intent_only:
            memory_padding = torch.ones_like(memory_padding)
        gate = self.intent_gate_scale()
        intent = intent * gate
        intent_padding = torch.zeros(intent.shape[:2], dtype=torch.bool, device=intent.device)
        if gate == 0.0:
            # A zero-valued key is not an absent key.  While the ramp is at zero
            # the intent tokens must be masked out as well, otherwise they still
            # take a share of the cross-attention softmax.
            intent_padding = torch.ones_like(intent_padding)
        memory = torch.cat([intent, local], dim=1)
        memory_padding = torch.cat([intent_padding, memory_padding], dim=1)
        return memory, memory_padding

    def intent_vector(self, bundle: ConditionBundle) -> torch.Tensor:
        """Return the projected intent summary ``z_shared`` of shape ``[B,D]``."""
        if self.intent is None:
            raise RuntimeError("intent_vector requires a model built with use_intent=True")
        memory, memory_padding = self.condition.encode_memory(bundle)
        intent = self.intent(memory, ~memory_padding)
        return self.condition_intent_projection(intent.mean(dim=1))

    def shared_vector(self, bundle: ConditionBundle) -> torch.Tensor:
        """Rectified shared semantics over the modalities the row exposes.

        This is the quantity the prototype objectives anchor and the FiLM path
        consumes, so it is the right vector to probe when asking whether the
        condition space became organised by reaction semantics.
        """
        if self.intent is None:
            raise RuntimeError("shared_vector requires a model built with use_intent=True")
        parts = self.condition.encode_parts(bundle)
        tilde, exposed, _available = self.rectified_summaries(parts)
        return self._aggregate_summary(tilde, exposed)

    def mfs_loss(self, bundle: ConditionBundle, labels: Optional[torch.Tensor] = None):
        """NOUS' ``L_rmc`` on the rectified video embedding.

        Deliberately recomputes ``R(video)`` rather than reusing the tensor the
        generator consumed: that path carries the training-time condition
        dropout, while the prototype objective must always see the conditional
        embedding (the prototypes describe the reaction, not the null branch).
        """
        if not self.use_mfs:
            return None
        if labels is None or self.mfs_prototypes.shape[0] == 0:
            return None
        pooled, valid = self.video_global_condition(bundle)
        targets = labels.to(pooled.device).long()
        targets = torch.where(valid, targets, torch.full_like(targets, -1))
        return relational_margin_loss(pooled, targets, self.mfs_prototypes, mu=self.mfs_mu, eps=self.mfs_eps)

    @torch.no_grad()
    def mfs_accuracy(self, bundle: ConditionBundle, labels: Optional[torch.Tensor] = None):
        if not self.use_mfs or labels is None or self.mfs_prototypes.shape[0] == 0:
            return None
        pooled, valid = self.video_global_condition(bundle)
        targets = labels.to(pooled.device).long()
        targets = torch.where(valid, targets, torch.full_like(targets, -1))
        return rectifier_accuracy(pooled, targets, self.mfs_prototypes)

    def intent_losses(
        self,
        ids: torch.Tensor,
        motion_lengths: torch.Tensor,
        bundle: ConditionBundle,
        weak: Optional[dict] = None,
        weights: Optional[IntentLossWeights] = None,
        condition_vector: Optional[torch.Tensor] = None,
        groups: Optional[torch.Tensor] = None,
    ) -> "IntentAuxLosses":
        """Auxiliary objectives that make the intent latent *mean* something.

        Four terms are combined:

        ``intent_motion``
            cosine distance between the condition intent and the motion intent
            encoded from the target token sequence.  This is what pulls all
            modalities into one shared motion-intent space.

        ``cross_modal``
            symmetric InfoNCE over the batch, using the motion intent as the
            positive partner.  A cosine term alone is satisfied by collapsing
            everything to one point; the contrastive term prevents that.

        ``modality_align``
            InfoNCE between the text-side and audio-side intent of the *same*
            sample.  In ReactMotion the transcript is a strict 1:1 partner of
            its audio, so this is the design document's "第一层：同样本配对"
            (section 5): the reliable within-dataset relation that does not
            depend on VIMO being paired with anything.

        ``semantic``
            weak-label classification (direction / intensity / height / turn)
            computed from the State358 observation.  These labels are the
            reason the latent stays probe-able and interpretable.
        """
        if self.intent is None:
            raise RuntimeError("intent_losses requires a model built with use_intent=True")
        weights = weights or IntentLossWeights()
        parts = self.condition.encode_parts(self._conditioned_bundle(bundle))
        memory, memory_padding = self.condition.memory_from_parts(parts)
        intent = self.intent(memory, ~memory_padding)
        if condition_vector is None:
            condition_vector = self.condition_intent_projection(intent.mean(dim=1))
        motion_vector = self.motion_intent(ids, motion_lengths)

        # --- prototype anchoring -------------------------------------------
        #
        # ``tilde`` is the rectified per-modality summary, i.e. the tensor the
        # FiLM path consumes.  Anchoring it to class prototypes makes the
        # condition space organised by reaction semantics rather than by visual
        # (or lexical) appearance.  Positives are class centroids and negatives
        # are the other centroids, so the objective cannot be satisfied by
        # collapsing every embedding onto one point.
        #
        # ``available`` follows the forced masks: a row that trained on audio
        # still contributes its text summary here, which doubles the number of
        # supervised (sample, modality) pairs per batch.
        tilde, exposed, available = self.rectified_summaries(parts)
        flat_emb = tilde.reshape(-1, tilde.shape[-1])
        flat_avail = available.reshape(-1)

        proto_losses: dict = {}
        proto_acc: dict = {}
        for name, buffer_name, target_key in (
            ("direction", "intent_proto_direction", "direction"),
            ("intensity", "intent_proto_intensity", "intensity"),
            ("vimo", "intent_proto_vimo", "vimo_class"),
        ):
            # A zero weight switches the anchor off entirely.  Computing it
            # anyway would still push gradient into the shared rectifier once
            # ``total`` is assembled, and it would clutter the logged breakdown
            # with a term that is not being optimised.
            if float(getattr(weights, f"proto_{name}")) == 0.0:
                continue
            table = getattr(self, buffer_name)
            target = None if weak is None else weak.get(target_key)
            if table.shape[0] == 0 or target is None:
                continue
            labels = target.unsqueeze(1).expand(-1, tilde.shape[1]).reshape(-1)
            labels = torch.where(flat_avail, labels, torch.full_like(labels, -1))
            loss = prototype_margin_loss(
                flat_emb, labels, table, mu=self.prototype_mu, eps=self.prototype_eps,
            )
            if loss is None:
                continue
            proto_losses[name] = loss
            acc = prototype_accuracy(flat_emb, labels, table)
            if acc is not None:
                proto_acc[f"proto_acc/{name}"] = acc

        # Instance-level alignment, down-weighted by how well posed the
        # condition -> motion relation is for that sample.  A motion driven by
        # thousands of transcripts cannot be identified from any one of them, so
        # those rows contribute little here while keeping their full weight in
        # the token loss and in the prototype objectives.
        l_motion = condition_vector.new_zeros(())
        n_conditions = None if weak is None else weak.get("n_conditions")
        if n_conditions is not None:
            weight = torch.clamp(
                float(weights.inst_tau) / n_conditions.clamp_min(1.0), max=1.0,
            )
            per_sample = 1.0 - F.cosine_similarity(
                self._aggregate_summary(tilde, available), motion_vector, dim=-1,
            )
            l_motion = (per_sample * weight).sum() / weight.sum().clamp_min(1e-6)
        l_cross = multi_positive_info_nce(
            condition_vector, motion_vector,
            groups=groups, temperature=weights.contrastive_temperature,
        )

        # Per-modality intent vectors for the ReactMotion text<->audio term.
        #
        # The two channels have to be read from the *same* row: text and audio
        # are a strict 1:1 pair in the manifest (8278 distinct feature files
        # each, no conflicts), so every transcript is the transcript of that
        # row's audio.  Grouping by ``motion_id`` instead would align one
        # utterance's text with a different utterance's audio, and one listener
        # reaction is shared by thousands of speaker lines.
        l_modality = condition_vector.new_zeros(())
        ready = parts["text_valid_forced"].any(dim=1) & parts["audio_valid_forced"].any(dim=1)
        rows = torch.where(ready)[0]
        if rows.numel() >= 2:
            text_intent = self.condition_intent_projection(
                self.intent(parts["text"][rows], parts["text_valid_forced"][rows]).mean(dim=1)
            )
            audio_intent = self.condition_intent_projection(
                self.intent(parts["audio"][rows], parts["audio_valid_forced"][rows]).mean(dim=1)
            )
            l_modality = info_nce(
                text_intent, audio_intent,
                temperature=weights.contrastive_temperature,
            )

        # Anti-collapse hinge.  The prototype margin already forbids the fully
        # collapsed solution, so this term is a secondary guard rather than the
        # main defence and carries a smaller weight than in earlier versions.
        l_reg = (
            variance_regularizer(condition_vector, weights.variance_gamma)
            + variance_regularizer(motion_vector, weights.variance_gamma)
        )

        l_sem = condition_vector.new_zeros(())
        semantic_parts: dict = {}
        if weak is not None:
            # Supervise the motion-side vector: the labels are measured from the
            # motion, so they are the reliable target there; the condition side
            # reaches them through the prototype objectives above.
            motion_logits = self.intent_heads(motion_vector)
            l_sem, semantic_parts = semantic_losses(
                motion_logits, weak,
                mask=weak.get("mask"),
                descriptor_mask=weak.get("descriptor_mask"),
            )

        total = (
            float(weights.motion) * l_motion
            + float(weights.cross_modal) * l_cross
            + float(weights.modality_align) * l_modality
            + float(weights.semantic) * l_sem
            + float(weights.regularisation) * l_reg
        )
        for name, value in proto_losses.items():
            total = total + float(getattr(weights, f"proto_{name}")) * value

        diagnostics = self._intent_diagnostics(condition_vector, motion_vector)
        diagnostics.update(proto_acc)
        return IntentAuxLosses(
            total=total, intent_motion=l_motion, semantic=l_sem,
            cross_modal=l_cross, regularisation=l_reg,
            modality_align=l_modality,
            proto_direction=proto_losses.get("direction"),
            proto_intensity=proto_losses.get("intensity"),
            proto_vimo=proto_losses.get("vimo"),
            semantic_parts=semantic_parts,
            diagnostics=diagnostics,
        )

    @torch.no_grad()
    def _intent_diagnostics(
        self, condition_vector: torch.Tensor, motion_vector: torch.Tensor,
    ) -> dict:
        """Report latent geometry so a collapse cannot hide behind falling losses.

        ``intent_motion`` is a cosine distance, and its global optimum is to map
        every input to one vector.  Watching only that number therefore cannot
        distinguish "the bottleneck learned the motion semantics" from "the
        bottleneck died".  Mean pairwise cosine near 1.0 and a per-dimension
        standard deviation far below the isotropic ``1/sqrt(D)`` are the two
        signatures of that failure, and both are cheap to compute on the batch
        that is already in memory.
        """
        out: dict = {}
        for name, vector in (("cond", condition_vector), ("motion", motion_vector)):
            if vector is None or vector.shape[0] < 2:
                continue
            normalised = F.normalize(vector.detach().float(), dim=-1)
            similarity = normalised @ normalised.t()
            n = similarity.shape[0]
            off_diagonal = ~torch.eye(n, dtype=torch.bool, device=similarity.device)
            out[f"pairwise_cos/{name}"] = similarity[off_diagonal].mean()
            out[f"per_dim_std/{name}"] = normalised.std(dim=0).mean()
        return out

    def loss(self, ids: torch.Tensor, motion_lengths: torch.Tensor, bundle: ConditionBundle,
             mask_prob: float = 0.5, mask_prob_min: Optional[float] = None) -> torch.Tensor:
        """Masked-token cross-entropy.

        ``mask_prob`` is the fraction of target tokens replaced by the mask
        token.  It is the single knob that decides how much the objective
        depends on the condition: measured on a converged checkpoint over a VIMO
        batch, the CE is 0.003 at 0.5 but 0.136 at 0.8 and 0.84 at 0.95, so
        below ~0.8 the model reconstructs the sequence from the visible context
        alone and the condition -- hence the intent -- receives almost no
        gradient.

        When ``mask_prob_min`` is given and is smaller than ``mask_prob``, the
        ratio is drawn per sample from ``U[mask_prob_min, mask_prob]``.  That is
        what the iterative decoder actually experiences: ``generate`` starts
        fully masked and reveals a shrinking fraction, so a single fixed ratio
        trains for one step of an eight-step schedule.
        """
        valid = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0) < motion_lengths.view(-1, 1)
        if mask_prob_min is None or float(mask_prob_min) >= float(mask_prob):
            mask = (torch.rand_like(ids.float()) < float(mask_prob)) & valid
        else:
            lo, hi = float(mask_prob_min), float(mask_prob)
            ratio = torch.rand(ids.shape[0], 1, device=ids.device).mul_(hi - lo).add_(lo)
            mask = (torch.rand_like(ids.float()) < ratio) & valid
        # Always supervise at least one valid position per sample.  This also
        # keeps tiny smoke-test batches from producing an empty CE tensor.
        for row in range(mask.shape[0]):
            if not bool(mask[row].any()):
                mask[row, int(torch.where(valid[row])[0][0])] = True
        masked = ids.masked_fill(mask, self.mask_id).masked_fill(~valid, self.pad_id)
        logits = self(masked, motion_lengths, bundle)
        return F.cross_entropy(logits.transpose(1, 2)[mask], ids[mask])

    @torch.no_grad()
    def generate(
        self,
        motion_lengths: torch.Tensor,
        bundle: ConditionBundle,
        temperature: float = 1.0,
        steps: int = 8,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """Iterative masked-token sampling, returning ``[B,N]`` State358 IDs.

        ``cfg_scale`` implements NOUS' classifier-free guidance (scale 4 at
        Stage-1).  The unconditional branch reuses the same null condition the
        training-time ``cond_drop_prob`` produces, so guidance is exactly the
        extrapolation the model was trained for.  ``cfg_scale=1.0`` is the plain
        conditional sampler and is what our other baselines use.
        """
        if motion_lengths.ndim != 1:
            raise ValueError("motion_lengths must be [B]")
        n = int(motion_lengths.max().item())
        ids = torch.full((motion_lengths.shape[0], n), self.mask_id, dtype=torch.long, device=motion_lengths.device)
        valid = torch.arange(n, device=ids.device).unsqueeze(0) < motion_lengths.view(-1, 1)
        ids = ids.masked_fill(~valid, self.pad_id)
        for step in range(max(1, int(steps))):
            logits = self(ids, motion_lengths, bundle).transpose(1, 2)
            if float(cfg_scale) != 1.0:
                uncond = self(ids, motion_lengths, bundle, force_drop_condition=True).transpose(1, 2)
                logits = uncond + float(cfg_scale) * (logits - uncond)
            logits = logits / max(float(temperature), 1e-5)
            sampled = torch.distributions.Categorical(logits=logits).sample()
            # Keep already-filled tokens and reveal a shrinking fraction of
            # masked positions, following HERO's mask-predict spirit.
            is_mask = ids.eq(self.mask_id)
            reveal = torch.zeros_like(is_mask)
            for row in range(ids.shape[0]):
                available = torch.where(is_mask[row] & valid[row])[0]
                take = max(1, int((available.numel() + max(1, steps - step) - 1) / max(1, steps - step)))
                if available.numel():
                    chosen = available[torch.randperm(available.numel(), device=ids.device)[:take]]
                    reveal[row, chosen] = True
            ids = torch.where(reveal, sampled, ids)
        # Any pathological unfilled position receives one final prediction.
        left = ids.eq(self.mask_id) & valid
        if left.any():
            logits = self(ids, motion_lengths, bundle).argmax(dim=1)
            ids = torch.where(left, logits, ids)
        return ids


# Checkpoint compatibility helpers
#
# Two kinds of key mismatch are expected and both are harmless:
#
# * Intent weights are absent when warm-starting from an intent-free
#   checkpoint.  The FiLM is zero-initialised, so the loaded model behaves
#   exactly like the original until the new path is trained.
# * ``condition.segment_embedding.weight`` is present in checkpoints written by
#   the interruptible-conditioning variant but has no counterpart here.  It is
#   zero-initialised and only consulted when ``ConditionBundle.segment_ids`` is
#   supplied, so dropping it cannot change behaviour.
#
# Anything else is a genuine architecture mismatch and must raise, otherwise a
# silently mis-loaded checkpoint produces plausible-looking but wrong numbers.

_INTENT_PREFIXES = ("intent", "intent_film", "intent_heads", "motion_intent", "condition_intent_projection")

# Prototype tables written into checkpoints before they became non-persistent.
# They are reconstructed from ``--prototypes_dir`` at training start and are not
# needed for inference, so they are dropped rather than shape-checked.
_PROTO_BUFFER_KEYS = ("intent_proto_direction", "intent_proto_intensity", "intent_proto_vimo")
# NOUS prototypes are frozen and training-only (the paper drops them at inference),
# so like the intent ones they are non-persistent buffers reinstalled from disk.
_MFS_BUFFER_KEYS = ("mfs_prototypes",)
_TOLERATED_UNEXPECTED = ("condition.segment_embedding.weight",)


def load_obs_token_state_dict(
    model: "ObsTokenTransformer", state: dict, strict: bool = True,
) -> tuple[list, list]:
    """Load ``state`` into ``model``, tolerating only the documented drift."""
    if isinstance(state, dict):
        state = {k: v for k, v in state.items() if k not in _PROTO_BUFFER_KEYS}
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [key for key in missing if not key.startswith(_INTENT_PREFIXES)]
    bad_unexpected = [key for key in unexpected if key not in _TOLERATED_UNEXPECTED]
    if strict and (bad_missing or bad_unexpected):
        raise RuntimeError(
            "ObsTokenTransformer state_dict mismatch: "
            f"missing={bad_missing[:8]} unexpected={bad_unexpected[:8]}"
        )
    return missing, unexpected


# Constructor kwargs that ``train_multimodal_obs.py`` records verbatim in
# ``payload["args"]``.  The names are deliberately identical to the argparse
# destinations, which is what makes the round trip below mechanical instead of
# a second, hand-maintained copy of the architecture description.
_OBS_TOKEN_CONSTRUCTOR_KEYS = (
    "codebook_size", "code_dim", "latent_dim", "layers", "heads", "dropout",
    "cond_dim", "text_vocab_size", "audio_vocab_size",
    "use_intent", "num_intent_tokens", "intent_layers", "intent_heads",
    "intent_latent_dim", "intent_semantic_hidden", "intent_gate_warmup_steps",
    "intent_dropout", "intent_only_prob", "prototype_mu", "prototype_eps",
    # NOUS Stage-1.  ``use_video_global`` adds no tensors, so unlike ``use_mfs``
    # it cannot be recovered from the state_dict and must come from the args.
    "use_mfs", "use_video_global", "cond_drop_prob", "mfs_mu", "mfs_eps", "mfs_hidden",
)

# Keys that only exist when ``use_intent=True``.  Used to recognise an intent
# checkpoint when ``payload["args"]`` is absent (older runs, or a bare
# ``state_dict`` handed over by an evaluation script).
_INTENT_MARKER_KEYS = ("intent.queries", "condition_intent_projection.1.weight", "intent_rectifier.delta.2.weight")
# A checkpoint carrying the NOUS modulator must rebuild with use_mfs=True, otherwise
# ``load_state_dict`` reports video_rectifier.* as unexpected and the model silently
# loses the very component under test.
_MFS_MARKER_KEYS = ("video_rectifier.delta.2.weight",)


def infer_obs_token_config(payload) -> dict:
    """Recover the constructor kwargs needed to rebuild a checkpointed model.

    Evaluation and rollout scripts previously did ``ObsTokenTransformer()``
    followed by ``load_state_dict(strict=True)``.  That hard-codes the
    intent-free architecture, so *every* one of them raised on a checkpoint
    trained with ``--use_intent`` (unexpected ``intent.*`` keys).  Rebuilding
    from the recorded args -- and falling back to the state_dict itself -- makes
    the intent path usable end to end without a second architecture registry.
    """
    if not isinstance(payload, dict):
        raise TypeError("checkpoint payload must be a mapping")
    state = payload.get("model", payload)
    raw_args = payload.get("args", {})
    if not isinstance(raw_args, dict):
        raw_args = {}
    config = {key: raw_args[key] for key in _OBS_TOKEN_CONSTRUCTOR_KEYS if key in raw_args}

    # The recorded args are the fast path; the state_dict is authoritative.  A
    # checkpoint that carries intent tensors must be rebuilt with the intent
    # modules even if the args file was lost.
    if any(key in state for key in _MFS_MARKER_KEYS):
        config["use_mfs"] = True
    config.setdefault("use_mfs", False)

    carries_intent = any(key in state for key in _INTENT_MARKER_KEYS)
    if carries_intent:
        config["use_intent"] = True
    config.setdefault("use_intent", False)

    if config["use_intent"]:
        queries = state.get("intent.queries")
        if queries is not None:
            config.setdefault("num_intent_tokens", int(queries.shape[0]))
        # ``condition_intent_projection`` is ``LayerNorm -> Linear``; output dim
        # is the latent dim the semantic heads and motion encoder share.
        projection = state.get("condition_intent_projection.1.weight")
        if projection is not None:
            config.setdefault("intent_latent_dim", int(projection.shape[0]))
        # ``intent.self_attn.layers.N`` gives the self-attention block count.
        layers = {
            int(key.split(".")[3])
            for key in state
            if key.startswith("intent.self_attn.layers.") and key.endswith(".norm1.weight")
        }
        if layers:
            config.setdefault("intent_layers", max(layers) + 1)
        if "intent_heads" not in config:
            # Head count is invisible in the tensor shapes (every in-projection
            # is [3*dim, dim] regardless of how it is split), so it cannot be
            # inferred and a wrong value loads *without* error while silently
            # splitting attention differently.  Warn instead of pretending.
            import warnings
            warnings.warn(
                "checkpoint carries intent weights but records no args, so "
                "intent_heads defaults to 8; if the run used another value the "
                "loaded model is not the trained one",
                RuntimeWarning,
            )
    return config


def load_obs_token_checkpoint(
    checkpoint: str, device=None, strict: bool = True, **overrides,
) -> tuple["ObsTokenTransformer", dict, list, list]:
    """Rebuild an :class:`ObsTokenTransformer` from a checkpoint and load it.

    Returns ``(model, payload, missing, unexpected)``.  ``overrides`` win over
    both the recorded args and the inferred values, which lets a caller force a
    different intent width (``num_intent_tokens=8``) when that is what the
    experiment needs.
    """
    payload = torch.load(str(checkpoint), map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint {checkpoint} does not contain a mapping payload")
    state = payload.get("model", payload)
    config = infer_obs_token_config(payload)
    config.update({key: value for key, value in overrides.items() if value is not None})
    model = ObsTokenTransformer(**config)
    missing, unexpected = load_obs_token_state_dict(model, state, strict=strict)
    if device is not None:
        model = model.to(device)
    return model, payload, missing, unexpected


class State358VQVAEAdapter:
    """Small adapter around the previously trained ReactMotion StateVQVAE."""

    def __init__(self, model: nn.Module, mean: torch.Tensor, std: torch.Tensor, codebook_size: int = 512):
        self.model = model.eval()
        self.mean = mean
        self.std = std
        self.codebook_size = int(codebook_size)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, checkpoint: str, code_impl: str) -> "State358VQVAEAdapter":
        import importlib.util
        spec = importlib.util.spec_from_file_location("hero_state_vqvae_impl", code_impl)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import StateVQVAE implementation: {code_impl}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        payload = torch.load(checkpoint, map_location="cpu")
        cfg = payload.get("args", {})
        model = module.StateVQVAE(
            state_dim=int(cfg.get("state_dim", 358)), nb_code=int(cfg.get("nb_code", 512)),
            code_dim=int(cfg.get("code_dim", 512)), down_t=int(cfg.get("down_t", 2)),
            stride_t=int(cfg.get("stride_t", 2)), width=int(cfg.get("width", 512)),
            depth=int(cfg.get("depth", 3)), mu=float(cfg.get("mu", 0.99)),
        )
        model.load_state_dict(payload["model"])
        base = checkpoint.rsplit("/", 1)[0]
        import numpy as np
        mean = torch.from_numpy(np.load(base + "/mean.npy")).float()
        std = torch.from_numpy(np.load(base + "/std.npy")).float()
        return cls(model, mean, std, codebook_size=int(cfg.get("nb_code", 512)))

    @torch.no_grad()
    def encode_normalized(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 3 or obs.shape[-1] != 358:
            raise ValueError(f"expected normalized obs [B,T,358], got {tuple(obs.shape)}")
        return self.model.encode(obs)

    @torch.no_grad()
    def decode_normalized(self, ids: torch.Tensor, seq_len: Optional[int] = None) -> torch.Tensor:
        out = self.model.decode(ids, seq_len=seq_len)
        return out * self.std.to(out.device) + self.mean.to(out.device)
