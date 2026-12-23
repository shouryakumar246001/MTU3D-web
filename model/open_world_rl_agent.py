"""
Open-World 3D Object Recognition Using Reinforcement Learning (OW3D-RL)
Reference PyTorch research architecture integrated with MTU3D.

Combines:
1. Point Cloud Transformer Encoder (FPS-style grouping + multi-head self-attention)
2. CLIP-aligned Open-Vocabulary Embedding & Unknown Energy/Cosine Rejection Head
3. Continual Learning Memory Bank (prototype EMA, experience replay, EWC Fisher penalty)
4. Deep Reinforcement Learning (Actor-Critic / PPO-style) Active Exploration Policy
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class OW3DRLConfig:
    in_channels: int = 6          # xyz + rgb (or xyz + normal)
    embed_dim: int = 256
    clip_dim: int = 512           # CLIP ViT-B/32 aligned space
    num_heads: int = 8
    num_layers: int = 4
    num_patches: int = 32
    unknown_cosine_thresh: float = 0.58
    replay_capacity: int = 2048
    ewc_lambda: float = 120.0
    action_dim: int = 6           # next-best-view / frontier actions


class PointCloudTransformerBlock(nn.Module):
    """Pre-LN Transformer block with multi-head self-attention over 3D point patches."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed, need_weights=True, average_attn_weights=True)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class PointCloudTransformerEncoder(nn.Module):
    """Tokenizes a 3D point cloud into local patch tokens and aggregates a global descriptor."""

    def __init__(self, cfg: OW3DRLConfig):
        super().__init__()
        self.cfg = cfg
        self.pos_embed = nn.Sequential(
            nn.Linear(3, cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(cfg.in_channels, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            [PointCloudTransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.num_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.embed_dim)
        self.to_clip = nn.Linear(cfg.embed_dim, cfg.clip_dim)

    def forward(self, pts: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        pts: [B, N, in_channels] where pts[..., :3] are XYZ coordinates.
        Returns normalized CLIP-aligned embedding and per-layer attention maps.
        """
        bsz, num_pts, _ = pts.shape
        stride = max(1, num_pts // self.cfg.num_patches)
        idx = torch.arange(0, num_pts, stride, device=pts.device)[: self.cfg.num_patches]
        sampled = pts[:, idx, :]  # [B, P, C]

        tokens = self.token_proj(sampled) + self.pos_embed(sampled[:, :, :3])
        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, tokens], dim=1)

        last_attn = None
        for blk in self.blocks:
            x, last_attn = blk(x)

        global_feat = self.out_norm(x[:, 0])
        clip_emb = F.normalize(self.to_clip(global_feat), dim=-1)
        return {
            "global_feat": global_feat,
            "clip_emb": clip_emb,
            "patch_tokens": x[:, 1:],
            "last_attn": last_attn,
        }


class ContinualMemoryBank:
    """
    Open-World Prototype Memory Bank with:
    - Unknown category detection via max cosine similarity threshold
    - Exponential Moving Average (EMA) prototype updates
    - Balanced Experience Replay buffer
    - Diagonal Fisher EWC regularization loss
    """

    def __init__(self, clip_dim: int = 512, unknown_thresh: float = 0.58, replay_capacity: int = 2048):
        self.clip_dim = clip_dim
        self.unknown_thresh = unknown_thresh
        self.replay_capacity = replay_capacity
        self.prototypes: Dict[str, torch.Tensor] = {}
        self.counts: Dict[str, int] = {}
        self.replay_embs: List[Tuple[str, torch.Tensor]] = []
        self.fisher_anchor: Dict[str, torch.Tensor] = {}
        self.fisher_weights: Dict[str, torch.Tensor] = {}

    def classify_open_world(self, emb: torch.Tensor) -> Dict[str, object]:
        """Predicts nearest known category or flags UNKNOWN if similarity < threshold."""
        emb = F.normalize(emb.detach(), dim=-1)
        if not self.prototypes:
            return {"label": "unknown", "is_unknown": True, "score": 0.0, "entropy": 1.0, "novelty": 1.0}

        labels = list(self.prototypes.keys())
        mat = torch.stack([self.prototypes[k] for k in labels], dim=0)  # [K, D]
        sims = torch.mv(mat, emb)
        probs = F.softmax(sims * 10.0, dim=0)
        best_idx = int(torch.argmax(sims).item())
        best_sim = float(sims[best_idx].item())
        entropy = float((-probs * torch.log(probs.clamp_min(1e-8))).sum().item() / max(1.0, math.log(max(2, len(labels)))))
        is_unknown = best_sim < self.unknown_thresh

        return {
            "label": "unknown" if is_unknown else labels[best_idx],
            "nearest_known": labels[best_idx],
            "is_unknown": is_unknown,
            "score": best_sim,
            "entropy": entropy,
            "novelty": max(0.0, min(1.0, 1.0 - best_sim)),
        }

    def register_or_update(self, label: str, emb: torch.Tensor, momentum: float = 0.25) -> None:
        """Continuously learns a novel category or refines an existing prototype."""
        emb = F.normalize(emb.detach(), dim=-1)
        if label not in self.prototypes:
            self.prototypes[label] = emb.clone()
            self.counts[label] = 1
        else:
            updated = (1.0 - momentum) * self.prototypes[label] + momentum * emb
            self.prototypes[label] = F.normalize(updated, dim=-1)
            self.counts[label] += 1

        self.replay_embs.append((label, emb.clone()))
        if len(self.replay_embs) > self.replay_capacity:
            self.replay_embs.pop(0)

    def snapshot_ewc(self, model: nn.Module, fisher_diag: Dict[str, torch.Tensor]) -> None:
        """Stores parameter anchors and Fisher importance diagonals to prevent forgetting."""
        self.fisher_anchor = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.fisher_weights = {n: f.detach().clone() for n, f in fisher_diag.items()}

    def ewc_loss(self, model: nn.Module, ewc_lambda: float = 120.0) -> torch.Tensor:
        if not self.fisher_anchor:
            return torch.tensor(0.0)
        penalty = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in self.fisher_anchor and name in self.fisher_weights:
                penalty = penalty + (self.fisher_weights[name] * (param - self.fisher_anchor[name]).pow(2)).sum()
        return 0.5 * ewc_lambda * penalty


class ActiveExplorationPPOAgent(nn.Module):
    """
    Deep RL Actor-Critic policy that chooses Next-Best-View / exploration frontier
    actions to maximize information gain and novel-category discovery.
    """

    def __init__(self, cfg: OW3DRLConfig):
        super().__init__()
        state_dim = cfg.clip_dim + 4  # embedding + [entropy, novelty, coverage, step_ratio]
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(128, cfg.action_dim)
        self.value_head = nn.Linear(128, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(state)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    @staticmethod
    def compute_reward(
        info_gain: float,
        novelty_score: float,
        entropy_reduction: float,
        step_cost: float = 0.05,
        alpha: float = 1.2,
        beta: float = 1.8,
        gamma: float = 1.0,
    ) -> float:
        """Multi-objective RL reward for open-world 3D object exploration."""
        return alpha * info_gain + beta * novelty_score + gamma * entropy_reduction - step_cost


class OpenWorld3DRLSystem(nn.Module):
    """Unified wrapper combining Point Cloud Transformer, Open-World Memory, and DRL Policy."""

    def __init__(self, cfg: Optional[OW3DRLConfig] = None):
        super().__init__()
        self.cfg = cfg or OW3DRLConfig()
        self.encoder = PointCloudTransformerEncoder(self.cfg)
        self.rl_agent = ActiveExplorationPPOAgent(self.cfg)
        self.memory = ContinualMemoryBank(
            clip_dim=self.cfg.clip_dim,
            unknown_thresh=self.cfg.unknown_cosine_thresh,
            replay_capacity=self.cfg.replay_capacity,
        )

    def step_explore(
        self,
        pts: torch.Tensor,
        coverage: float,
        step_ratio: float,
    ) -> Dict[str, object]:
        enc = self.encoder(pts)
        emb = enc["clip_emb"][0]
        ow_pred = self.memory.classify_open_world(emb)

        meta = torch.tensor(
            [ow_pred["entropy"], ow_pred["novelty"], coverage, step_ratio],
            device=emb.device,
            dtype=emb.dtype,
        )
        state = torch.cat([emb, meta], dim=0).unsqueeze(0)
        logits, value = self.rl_agent(state)
        probs = F.softmax(logits, dim=-1)[0]
        action = int(torch.argmax(probs).item())

        return {
            "action": action,
            "action_probs": probs.detach().cpu().tolist(),
            "value": float(value.item()),
            "prediction": ow_pred,
            "clip_emb": emb.detach(),
            "last_attn": enc["last_attn"],
        }
