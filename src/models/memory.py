import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

import torch
import torch.nn as nn


@dataclass
class MemoryEntry:
    type: str  # "static" or "dynamic"
    char_id: int
    feat: torch.Tensor
    panel_idx: int
    meta: dict = field(default_factory=dict)


class MemoryBank:
    def __init__(self, feature_dim=256, max_dynamic_size=32, lambda_time=5.0):
        self.feature_dim = feature_dim
        self.max_dynamic_size = max_dynamic_size
        self.lambda_time = lambda_time

        # Dictionary mapping char_id -> List[MemoryEntry]
        self.entries: Dict[int, List[MemoryEntry]] = {}

    def init_static(self, static_feats: Dict[int, List[torch.Tensor]]):
        """
        Initialize memory with artist-provided static reference features.
        static_feats: dict {char_id: [tensor_feat_1, tensor_feat_2, ...]}
        """
        for cid, feats in static_feats.items():
            if cid not in self.entries:
                self.entries[cid] = []

            # Static entries have panel_idx = -1 (or 0), never removed
            for f in feats:
                entry = MemoryEntry(
                    type="static",
                    char_id=cid,
                    feat=f.detach().cpu(),
                    panel_idx=-1,
                    meta={"source": "reference"}
                )
                self.entries[cid].append(entry)

    def add_dynamic(self, char_id: int, feat: torch.Tensor, panel_idx: int, meta: dict = None):
        """
        Update memory with dynamic features extracted from generated line-art.
        Implements FIFO eviction for dynamic entries.
        """
        if char_id not in self.entries:
            self.entries[char_id] = []

        entries = self.entries[char_id]

        # Filter dynamic indices
        dyn_indices = [i for i, e in enumerate(entries) if e.type == "dynamic"]

        # FIFO Eviction if capacity exceeded
        if len(dyn_indices) >= self.max_dynamic_size:
            # Remove the oldest dynamic entry (first in the list among dynamic ones)
            pop_idx = dyn_indices[0]
            entries.pop(pop_idx)

        new_entry = MemoryEntry(
            type="dynamic",
            char_id=char_id,
            feat=feat.detach().cpu(),
            panel_idx=panel_idx,
            meta=meta or {}
        )
        self.entries[char_id].append(new_entry)

    def get_static_dynamic(self, char_id: int) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int]]:
        """
        Retrieve separate lists for static and dynamic features for a character.
        Returns: (static_feats, dynamic_feats, dynamic_panel_indices)
        """
        static_feats = []
        dyn_feats = []
        dyn_panels = []

        if char_id in self.entries:
            for e in self.entries[char_id]:
                if e.type == "static":
                    static_feats.append(e.feat)
                elif e.type == "dynamic":
                    dyn_feats.append(e.feat)
                    dyn_panels.append(e.panel_idx)

        return static_feats, dyn_feats, dyn_panels


class SimilarityInterpreter(nn.Module):
    """
    Section 5.2.2: Similarity Interpreter
    Computes attention between current context query and memory entries.
    Includes Temporal Recency Kernel for dynamic entries.
    """

    def __init__(self, input_dim=256, hidden_dim=256, lambda_time=5.0):
        super().__init__()
        self.lambda_time = lambda_time

        # Projections for Query construction
        # Query u = W_u([g_t; e_text]) -> dim * 2 input
        self.W_u = nn.Linear(input_dim * 2, hidden_dim)

        # Attention Projections
        self.W_s = nn.Linear(hidden_dim, hidden_dim)  # Static keys
        self.W_d = nn.Linear(hidden_dim, hidden_dim)  # Dynamic keys

        # Gating Mechanism
        # eta = sigmoid(v^T [g_t; e_text])
        self.gate_vec = nn.Linear(input_dim * 2, 1)

        # Final Fusion
        # h_tilde = psi([canonical_static; m_t_c])
        self.fuse = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
            self,
            g_t: torch.Tensor,
            e_text_c: torch.Tensor,
            static_feats: List[torch.Tensor],
            dyn_feats: List[torch.Tensor],
            dyn_panels: List[int],
            cur_panel_idx: int,
            canonical_static: torch.Tensor,
            device: torch.device
    ):
        """
        Args:
            g_t: (B, D) Global conti feature
            e_text_c: (B, D) Text embedding for character c
            static_feats: List of (D,) tensors
            dyn_feats: List of (D,) tensors
            dyn_panels: List of ints
            cur_panel_idx: int
            canonical_static: (B, D) Mean pooled static features
        """
        B = g_t.size(0)

        # 1. Construct Query u_t,c
        # (B, D*2)
        concat_input = torch.cat([g_t, e_text_c], dim=-1)
        u = self.W_u(concat_input)  # (B, H)

        # 2. Static Memory Attention
        if len(static_feats) > 0:
            # S: (K_s, D) -> (1, K_s, D)
            S = torch.stack(static_feats, dim=0).to(device).unsqueeze(0)

            # Scores: u * W_s * S^T
            # (B, H) @ (D, H)^T -> (B, H) ... simplified:
            # Query is (B, H), Key is (K_s, H)
            # (B, 1, H) @ (1, H, K_s) -> (B, 1, K_s)

            keys_s = self.W_s(S)  # (1, K_s, H)
            scores_s = torch.matmul(u.unsqueeze(1), keys_s.transpose(-2, -1))  # (B, 1, K_s)
            scores_s = scores_s / math.sqrt(u.size(-1))

            alpha = torch.softmax(scores_s, dim=-1)  # (B, 1, K_s)

            # Weighted Sum
            # (B, 1, K_s) @ (1, K_s, D) -> (B, 1, D)
            s_tc = torch.matmul(alpha, S).squeeze(1)  # (B, D)
        else:
            s_tc = torch.zeros_like(g_t)

        # 3. Dynamic Memory Attention with Recency
        if len(dyn_feats) > 0:
            D_mem = torch.stack(dyn_feats, dim=0).to(device).unsqueeze(0)  # (1, K_d, D)

            keys_d = self.W_d(D_mem)  # (1, K_d, H)
            scores_d = torch.matmul(u.unsqueeze(1), keys_d.transpose(-2, -1))  # (B, 1, K_d)
            scores_d = scores_d / math.sqrt(u.size(-1))

            # Temporal Recency Kernel
            # delta_t = t - t_i
            delta_t = torch.tensor(
                [cur_panel_idx - p for p in dyn_panels],
                device=device, dtype=torch.float32
            ).view(1, 1, -1)  # (1, 1, K_d)

            kappa = torch.exp(-delta_t / self.lambda_time)

            # Combine attention score and recency (log-space addition for stability)
            # score * kappa in prob space <=> score + log(kappa) in logit space
            # epsilon added to avoid log(0)
            scores_d = scores_d + torch.log(kappa + 1e-6)

            beta = torch.softmax(scores_d, dim=-1)
            d_tc = torch.matmul(beta, D_mem).squeeze(1)  # (B, D)
        else:
            d_tc = torch.zeros_like(g_t)

        # 4. Gating and Fusion
        # eta = sigmoid(Linear([g_t; e_text]))
        eta = torch.sigmoid(self.gate_vec(concat_input))  # (B, 1)

        # m = eta * s + (1 - eta) * d
        m_tc = eta * s_tc + (1 - eta) * d_tc

        # Final Token Construction
        # h_tilde = MLP([canonical_static; m_tc])
        fused_input = torch.cat([canonical_static, m_tc], dim=-1)
        h_tilde = self.fuse(fused_input)

        return h_tilde