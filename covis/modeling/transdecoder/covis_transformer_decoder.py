"""
This file may have been modified by Bytedance Ltd. and/or its affiliates (“Bytedance's Modifications”).
All Bytedance's Modifications are Copyright (year) Bytedance Ltd. and/or its affiliates. 

Reference: https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/modeling/transformer_decoder/mask2former_transformer_decoder.py
"""

import logging
import fvcore.nn.weight_init as weight_init
from typing import Optional
import numpy as np
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d
from detectron2.utils.registry import Registry

from .position_encoding import PositionEmbeddingSine


TRANSFORMER_DECODER_REGISTRY = Registry("TRANSFORMER_MODULE")
TRANSFORMER_DECODER_REGISTRY.__doc__ = """
Registry for transformer module in MaskFormer.
"""


def build_transformer_decoder(cfg, in_channels, mask_classification=True):
    """
    Build a instance embedding branch from `cfg.MODEL.INS_EMBED_HEAD.NAME`.
    """
    name = cfg.MODEL.MASK_FORMER.TRANSFORMER_DECODER_NAME
    return TRANSFORMER_DECODER_REGISTRY.get(name)(cfg, in_channels, mask_classification)


def get_classification_logits(x, text_classifier, logit_scale, num_templates=None):
    # x in shape of [B, *, C]
    # text_classifier in shape of [num_classes, C]
    # logit_scale is a learnable scalar https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/model.py#L201
    # return: [B, *, num_classes]
    x = F.normalize(x, dim=-1)
    B = x.shape[0]
    logit_scale = torch.clamp(logit_scale.exp(), max=100)
    pred_logits = logit_scale * x @ text_classifier.T # B, *, N + 1
    # max ensembel as in OpenSeg/ODISE
    final_pred_logits = []
    cur_idx = 0
    for num_t in num_templates: 
        final_pred_logits.append(pred_logits[:, :, cur_idx: cur_idx + num_t].max(-1).values)
        cur_idx += num_t
    final_pred_logits.append(pred_logits[:, :, -1]) # the last classifier is for void
    final_pred_logits = torch.stack(final_pred_logits, dim=-1)
    return final_pred_logits

# Ref: https://github.com/NVlabs/ODISE/blob/e97b06c424c575fec9fc5368dd4b3e050d91abc4/odise/modeling/meta_arch/odise.py#L923
class MaskPooling(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x, mask):
        """
        Args:
            x: [B, C, H, W]
            mask: [B, Q, H, W]
        """
        if not x.shape[-2:] == mask.shape[-2:]:
            # reshape mask to x
            mask = F.interpolate(mask, size=x.shape[-2:], mode='bilinear', align_corners=False)
        with torch.no_grad():
            mask = mask.detach()
            mask = (mask > 0).to(mask.dtype)
            denorm = mask.sum(dim=(-1, -2), keepdim=True) + 1e-8

        mask_pooled_x = torch.einsum(
            "bchw,bqhw->bqc",
            x,
            mask / denorm,
        )
        return mask_pooled_x


class MaskGuidUOT(nn.Module):
    def __init__(
        self,
        epsilon: float = 0.07,
        mass_relaxation: float = 0.40,
        sinkhorn_iterations: int = 20,
        mask_weight: float = 0.08,
        mask_floor: float = 0.05,
        detach_transport: bool = True,
        max_tokens: int = 1024,
        numerical_eps: float = 1e-6,
        feature_norm_eps: float = 1e-4,
    ):
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if mass_relaxation <= 0:
            raise ValueError("mass_relaxation must be positive")
        if sinkhorn_iterations < 1:
            raise ValueError("sinkhorn_iterations must be at least 1")
        if mask_weight < 0.0:
            raise ValueError("mask_weight must be non-negative")
        if not 0.0 < mask_floor <= 1.0:
            raise ValueError("mask_floor must lie in (0, 1]")
        if numerical_eps <= 0.0:
            raise ValueError("numerical_eps must be positive")
        if feature_norm_eps <= 0.0:
            raise ValueError("feature_norm_eps must be positive")

        self.epsilon = float(epsilon)
        self.mass_relaxation = float(mass_relaxation)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.mask_weight = float(mask_weight)
        self.mask_floor = float(mask_floor)
        self.detach_transport = bool(detach_transport)
        self.max_tokens = int(max_tokens)
        self.numerical_eps = float(numerical_eps)
        self.feature_norm_eps = float(feature_norm_eps)

    def _safe_normalize(self, features: Tensor) -> Tensor:
        """Normalize valid vectors without amplifying near-zero FP16 values."""
        norm = torch.linalg.vector_norm(features, dim=-1, keepdim=True)
        normalized = features / norm.clamp_min(self.feature_norm_eps)
        return torch.where(norm > self.feature_norm_eps, normalized, features)

    def _limit_spatial_tokens(self, clip_features: Tensor) -> Tensor:
        """Downsample dense CLIP maps to bound the Q x HW transport matrix."""
        if self.max_tokens <= 0:
            return clip_features

        height, width = clip_features.shape[-2:]
        num_tokens = height * width
        if num_tokens <= self.max_tokens:
            return clip_features

        scale = (self.max_tokens / float(num_tokens)) ** 0.5
        target_h = max(1, int(round(height * scale)))
        target_w = max(1, int(round(width * scale)))
        while target_h * target_w > self.max_tokens:
            if target_h >= target_w and target_h > 1:
                target_h -= 1
            elif target_w > 1:
                target_w -= 1
            else:
                break
        return F.adaptive_avg_pool2d(clip_features, (target_h, target_w))

    def _build_cost(
        self,
        query_features: Tensor,
        clip_tokens: Tensor,
        mask_prior: Tensor,
    ) -> Tensor:
        """Build the joint semantic-and-spatial OT ground cost.

        D_ij = 1 - cos(q_i, c_j)
               - lambda_m log(m_0 + (1 - m_0) m_ij).
        """
        query_features = self._safe_normalize(query_features)
        clip_tokens = self._safe_normalize(clip_tokens)

        semantic_similarity = torch.einsum(
            "bqd,bnd->bqn", query_features, clip_tokens
        )
        semantic_cost = 1.0 - semantic_similarity

        soft_prior = self.mask_floor + (1.0 - self.mask_floor) * mask_prior
        spatial_cost = -torch.log(soft_prior.clamp_min(self.numerical_eps))
        return semantic_cost + self.mask_weight * spatial_cost

    def _unbalanced_sinkhorn(
        self,
        cost: Tensor,
        query_mass: Tensor,
        token_mass: Tensor,
    ) -> Tensor:
        """Log-domain generalized Sinkhorn with two KL-relaxed marginals.

        The updates solve the entropically regularized UOT scaling equations:
            u = (a / (K v)) ** tau,
            v = (b / (K^T u)) ** tau,
        where K = exp(-D / epsilon) and
              tau = rho / (rho + epsilon).
        """
        original_dtype = cost.dtype
        cost = cost.float()
        query_mass = query_mass.float()
        token_mass = token_mass.float()

        log_kernel = -cost / self.epsilon
        log_query_mass = torch.log(query_mass.clamp_min(self.numerical_eps))
        log_token_mass = torch.log(token_mass.clamp_min(self.numerical_eps))
        log_u = torch.zeros_like(log_query_mass)
        log_v = torch.zeros_like(log_token_mass)
        tau = self.mass_relaxation / (
            self.mass_relaxation + self.epsilon
        )

        for _ in range(self.sinkhorn_iterations):
            log_kv = torch.logsumexp(
                log_kernel + log_v.unsqueeze(-2), dim=-1
            )
            log_u = tau * (log_query_mass - log_kv)

            log_ktu = torch.logsumexp(
                log_kernel + log_u.unsqueeze(-1), dim=-2
            )
            log_v = tau * (log_token_mass - log_ktu)

        log_plan = (
            log_u.unsqueeze(-1) + log_kernel + log_v.unsqueeze(-2)
        )
        plan = torch.exp(log_plan.clamp(min=-30.0, max=30.0))
        return plan.to(dtype=original_dtype)

    def forward(
        self,
        query_features: Tensor,
        clip_features: Tensor,
        mask_logits: Tensor,
    ) -> Tensor:
        """
        Args:
            query_features: [B, Q, D], condition-adapted instance embeddings.
            clip_features: [B, D, Hc, Wc], CLIP-projected spatial features.
            mask_logits: [B, Q, Hm, Wm], final predicted mask logits.

        Returns:
            One-way CLIP-corrected query embeddings, [B, Q, D].
        """
        output_dtype = query_features.dtype
        clip_features = self._limit_spatial_tokens(clip_features)
        batch_size, _, clip_h, clip_w = clip_features.shape
        num_queries = query_features.shape[1]
        num_tokens = clip_h * clip_w

        mask_prior = F.interpolate(
            mask_logits,
            size=(clip_h, clip_w),
            mode="bilinear",
            align_corners=False,
        ).sigmoid().flatten(2).detach()

        query_anchor = self._safe_normalize(query_features.float())
        clip_tokens = self._safe_normalize(
            clip_features.float().flatten(2).transpose(1, 2)
        )

        query_mass = torch.full(
            (batch_size, num_queries),
            1.0 / max(num_queries, 1),
            device=query_features.device,
            dtype=torch.float32,
        )
        token_mass = torch.full(
            (batch_size, num_tokens),
            1.0 / max(num_tokens, 1),
            device=query_features.device,
            dtype=torch.float32,
        )

        if self.detach_transport:
            with torch.no_grad():
                cost = self._build_cost(
                    query_anchor.detach(), clip_tokens.detach(), mask_prior
                )
                transport = self._unbalanced_sinkhorn(
                    cost, query_mass, token_mass
                ).float()
        else:
            cost = self._build_cost(query_anchor, clip_tokens, mask_prior)
            transport = self._unbalanced_sinkhorn(
                cost, query_mass, token_mass
            ).float()

        received_mass = transport.sum(
            dim=-1, keepdim=True
        ).clamp_min(self.numerical_eps)
        clip_barycenter = torch.einsum(
            "bqn,bnd->bqd", transport, clip_tokens
        ) / received_mass
        clip_barycenter = self._safe_normalize(clip_barycenter)

        reliability = (
            received_mass / query_mass.unsqueeze(-1)
        ).clamp(min=0.0, max=1.0)

        updated_query = self._safe_normalize(
            query_anchor + reliability * clip_barycenter
        )
        return updated_query.to(dtype=output_dtype)


class SelfAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt,
                     tgt_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(self, tgt,
                    tgt_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)
        
        return tgt

    def forward(self, tgt,
                tgt_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, tgt_mask,
                                    tgt_key_padding_mask, query_pos)
        return self.forward_post(tgt, tgt_mask,
                                 tgt_key_padding_mask, query_pos)


class CrossAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     memory_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        
        return tgt

    def forward_pre(self, tgt, memory,
                    memory_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)

        return tgt

    def forward(self, tgt, memory,
                memory_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, memory_mask,
                                    memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, memory_mask,
                                 memory_key_padding_mask, pos, query_pos)


class FFNLayer(nn.Module):

    def __init__(self, d_model, dim_feedforward=2048, dropout=0.0,
                 activation="relu", normalize_before=False):
        super().__init__()
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm = nn.LayerNorm(d_model)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt):
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(self, tgt):
        tgt2 = self.norm(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(self, tgt):
        if self.normalize_before:
            return self.forward_pre(tgt)
        return self.forward_post(tgt)


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

@TRANSFORMER_DECODER_REGISTRY.register()
class MultiScaleMaskedTransformerDecoder(nn.Module):

    @configurable
    def __init__(
        self,
        in_channels,
        mask_classification=True,
        *,
        num_classes: int,
        hidden_dim: int,
        num_queries: int,
        nheads: int,
        dim_feedforward: int,
        dec_layers: int,
        pre_norm: bool,
        mask_dim: int,
        enforce_input_project: bool,
        clip_embedding_dim: int,
        raw_clip_dim: Optional[int] = None,
        mcuot_epsilon: float = 0.07,
        mcuot_mass_relaxation: float = 0.40,
        mcuot_sinkhorn_iterations: int = 20,
        mcuot_mask_weight: float = 0.08,
        mcuot_mask_floor: float = 0.05,
        mcuot_detach_transport: bool = True,
        mcuot_max_tokens: int = 1024,
        detach_raw_clip: bool = True,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            in_channels: channels of the input features
            mask_classification: whether to add mask classifier or not
            num_classes: number of classes
            hidden_dim: Transformer feature dimension
            num_queries: number of queries
            nheads: number of heads
            dim_feedforward: feature dimension in feedforward network
            enc_layers: number of Transformer encoder layers
            dec_layers: number of Transformer decoder layers
            pre_norm: whether to use pre-LayerNorm or not
            mask_dim: mask feature dimension
            enforce_input_project: add input project 1x1 conv even if input
                channels and hidden dim is identical
        """
        super().__init__()

        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification

        # positional encoding
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        
        # define Transformer decoder here
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()

        for _ in range(self.num_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_ffn_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

        self.decoder_norm = nn.LayerNorm(hidden_dim)

        self.num_queries = num_queries
        # learnable query features
        self.query_feat = nn.Embedding(num_queries, hidden_dim)
        # learnable query p.e.
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # level embedding (we always use 3 scales)
        self.num_feature_levels = 3
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())

        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

        self.mask_pooling = MaskPooling()
        self._mask_pooling_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim))
        self.class_embed = MLP(hidden_dim, hidden_dim, clip_embedding_dim, 3)

        self.depcls_proj = MLP(hidden_dim, hidden_dim, clip_embedding_dim, 3)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dep_film_gamma = nn.Linear(clip_embedding_dim, clip_embedding_dim)
        self.dep_film_beta = nn.Linear(clip_embedding_dim, clip_embedding_dim)
        self.dep_gamma_query = nn.Parameter(
            torch.zeros(1, num_queries, clip_embedding_dim)
        )
        self.dep_beta_query = nn.Parameter(
            torch.zeros(1, num_queries, clip_embedding_dim)
        )

        self.dep_film_scale = 0.1

        self.raw_clip_dim = (
            clip_embedding_dim if raw_clip_dim is None else raw_clip_dim
        )
        if self.raw_clip_dim != clip_embedding_dim:
            raise ValueError(
                "MaskGuidUOT requires post-projection CLIP spatial features in "
                f"clip_embedding_dim={clip_embedding_dim}, but RAW_CLIP_DIM="
                f"{self.raw_clip_dim}. Apply the original CLIP visual projection "
                "before calling the decoder instead of learning a random mapping."
        )
        self.detach_raw_clip = detach_raw_clip

        self.mask_guid_uot = MaskGuidUOT(
            epsilon=mcuot_epsilon,
            mass_relaxation=mcuot_mass_relaxation,
            sinkhorn_iterations=mcuot_sinkhorn_iterations,
            mask_weight=mcuot_mask_weight,
            mask_floor=mcuot_mask_floor,
            detach_transport=mcuot_detach_transport,
            max_tokens=mcuot_max_tokens,
        )

    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification
        
        ret["num_classes"] = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES
        ret["hidden_dim"] = cfg.MODEL.MASK_FORMER.HIDDEN_DIM
        ret["num_queries"] = cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES
        # Transformer parameters:
        ret["nheads"] = cfg.MODEL.MASK_FORMER.NHEADS
        ret["dim_feedforward"] = cfg.MODEL.MASK_FORMER.DIM_FEEDFORWARD

        # NOTE: because we add learnable query features which requires supervision,
        # we add minus 1 to decoder layers to be consistent with our loss
        # implementation: that is, number of auxiliary losses is always
        # equal to number of decoder layers. With learnable query features, the number of
        # auxiliary losses equals number of decoders plus 1.
        assert cfg.MODEL.MASK_FORMER.DEC_LAYERS >= 1
        ret["dec_layers"] = cfg.MODEL.MASK_FORMER.DEC_LAYERS - 1
        ret["pre_norm"] = cfg.MODEL.MASK_FORMER.PRE_NORM
        ret["enforce_input_project"] = cfg.MODEL.MASK_FORMER.ENFORCE_INPUT_PROJ

        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["clip_embedding_dim"] = cfg.MODEL.COVIS.EMBED_DIM

        covis_cfg = cfg.MODEL.COVIS

        def _get_mcuot(name, legacy_name, default):
            if hasattr(covis_cfg, name):
                return getattr(covis_cfg, name)
            return getattr(covis_cfg, legacy_name, default)

        ret["raw_clip_dim"] = getattr(
            covis_cfg, "RAW_CLIP_DIM", covis_cfg.EMBED_DIM
        )
        ret["mcuot_epsilon"] = _get_mcuot(
            "MCUOT_EPSILON", "MCBOT_EPSILON", 0.07
        )
        ret["mcuot_mass_relaxation"] = _get_mcuot(
            "MCUOT_MASS_RELAXATION", "MCBOT_MASS_RELAXATION", 0.40
        )
        ret["mcuot_sinkhorn_iterations"] = _get_mcuot(
            "MCUOT_SINKHORN_ITERS", "MCBOT_SINKHORN_ITERS", 20
        )
        ret["mcuot_mask_weight"] = _get_mcuot(
            "MCUOT_MASK_WEIGHT", "MCBOT_MASK_WEIGHT", 0.08
        )
        ret["mcuot_mask_floor"] = _get_mcuot(
            "MCUOT_MASK_FLOOR", "MCBOT_MASK_FLOOR", 0.05
        )
        ret["mcuot_detach_transport"] = _get_mcuot(
            "MCUOT_DETACH_TRANSPORT", "MCBOT_DETACH_TRANSPORT", True
        )
        ret["mcuot_max_tokens"] = _get_mcuot(
            "MCUOT_MAX_TOKENS", "MCBOT_MAX_TOKENS", 1024
        )
        ret["detach_raw_clip"] = getattr(
            covis_cfg, "DETACH_RAW_CLIP", True
        )
        return ret

    def forward(
        self,
        x,
        mask_features,
        cls_token,
        mask=None,
        text_classifier=None,
        num_templates=None,
        raw_clip_features=None,
    ):
        assert len(x) == self.num_feature_levels
        src = []
        pos = []
        size_list = []

        del mask
        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos.append(self.pe_layer(x[i], None).flatten(2))
            src.append(self.input_proj[i](x[i]).flatten(2) + self.level_embed.weight[i][None, :, None])

            pos[-1] = pos[-1].permute(2, 0, 1)
            src[-1] = src[-1].permute(2, 0, 1)
        _, bs, _ = src[0].shape
        # QxNxC
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)


        predictions_class = []
        predictions_mask = []

        outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
            output,
            mask_features,
            cls_token,
            attn_mask_target_size=size_list[0],
            text_classifier=text_classifier,
            num_templates=num_templates,
            raw_clip_features=raw_clip_features,
            apply_mask_guid_uot=(self.num_layers == 0),
        )
        predictions_class.append(outputs_class)
        predictions_mask.append(outputs_mask)

        # transofmer encoder
        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            # attention: cross-attention first
            output = self.transformer_cross_attention_layers[i](
                output, 
                src[level_index], # multi-scale information with depth enhancement
                memory_mask=attn_mask,
                memory_key_padding_mask=None,  # here we do not apply masking on padded region
                pos=pos[level_index], 
                query_pos=query_embed
            )
            output = self.transformer_self_attention_layers[i](
                output, 
                tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=query_embed
            )
            # FFN
            output = self.transformer_ffn_layers[i](
                output
            )

            outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
                output,
                mask_features,
                cls_token,
                attn_mask_target_size=size_list[(i + 1) % self.num_feature_levels],
                text_classifier=text_classifier,
                num_templates=num_templates,
                raw_clip_features=raw_clip_features,
                apply_mask_guid_uot=(i == self.num_layers - 1),
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)

        assert len(predictions_class) == self.num_layers + 1

        out = {
            'pred_logits': predictions_class[-1],
            'pred_masks': predictions_mask[-1],
            'aux_outputs': self._set_aux_loss(
                predictions_class if self.mask_classification else None, predictions_mask
            )
        }
        return out

    def forward_prediction_heads(
        self,
        output,
        mask_features,
        cls_token,
        attn_mask_target_size,
        text_classifier,
        num_templates,
        raw_clip_features=None,
        apply_mask_guid_uot=False,
    ):
        decoder_output = self.decoder_norm(output)
        decoder_output = decoder_output.transpose(0, 1)
        mask_embed = self.mask_embed(decoder_output)

        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)

        maskpool_embeddings = self.mask_pooling(x=mask_features, mask=outputs_mask)
        maskpool_embeddings = self._mask_pooling_proj(maskpool_embeddings)
        pre_cls = maskpool_embeddings + decoder_output
        class_embed = self.class_embed(pre_cls)

        dep_vec = F.adaptive_max_pool2d(cls_token, (1, 1)).flatten(1)
        dep_vec = dep_vec.unsqueeze(1).expand(-1, self.num_queries, -1)

        dep_cond = self.depcls_proj(dep_vec)

        gamma = self.dep_film_gamma(
            dep_cond + self.dep_gamma_query
        )
        beta = self.dep_film_beta(
            dep_cond + self.dep_beta_query
        )

        gamma = torch.tanh(gamma) * self.dep_film_scale
        beta = torch.tanh(beta) * self.dep_film_scale
        class_embed = class_embed * (1.0 + gamma) + beta

        if apply_mask_guid_uot and raw_clip_features is not None:
            clip_features = raw_clip_features
            if isinstance(clip_features, (list, tuple)):
                if len(clip_features) != 1:
                    raise ValueError(
                        "raw_clip_features contains multiple feature levels. "
                        "Select the intended post-projection CLIP spatial map "
                        "explicitly before calling the decoder."
                    )
                clip_features = clip_features[0]
            if clip_features.ndim != 4:
                raise ValueError(
                    "raw_clip_features must be [B, C, H, W] or [B, H, W, C], "
                    f"got {clip_features.shape}"
                )

            if clip_features.shape[1] == self.raw_clip_dim:
                pass
            elif clip_features.shape[-1] == self.raw_clip_dim:
                clip_features = clip_features.permute(0, 3, 1, 2).contiguous()
            else:
                raise ValueError(
                    "raw_clip_features channel count does not match "
                    f"RAW_CLIP_DIM={self.raw_clip_dim}; got shape "
                    f"{clip_features.shape}"
                )

            if self.detach_raw_clip:
                clip_features = clip_features.detach()
            class_embed = self.mask_guid_uot(
                query_features=class_embed,
                clip_features=clip_features,
                mask_logits=outputs_mask,
            )

        outputs_class = get_classification_logits(
            class_embed, text_classifier, self.logit_scale, num_templates
        )

        # NOTE: prediction is of higher-resolution
        # [B, Q, H, W] -> [B, Q, H*W] -> [B, h, Q, H*W] -> [B*h, Q, HW]
        attn_mask = F.interpolate(outputs_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        # must use bool type
        # If a BoolTensor is provided, positions with ``True`` are not allowed to attend while ``False`` values will be unchanged.
        attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5).bool()
        attn_mask = attn_mask.detach()

        return outputs_class, outputs_mask, attn_mask

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if self.mask_classification:
            return [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
            ]
        else:
            return [{"pred_masks": b} for b in outputs_seg_masks[:-1]]
