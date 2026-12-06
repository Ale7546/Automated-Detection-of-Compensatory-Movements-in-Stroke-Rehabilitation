"""
stgcn.py  --  Spatio-Temporal Graph Convolutional Network
              with optional Spatial Attention (Option 3 / Phase 4)

Architecture:
    Input  (B, C_in, T, V)   -- batch x features x time x joints
    4x ST-GCN Blocks          -- spatial GCN + temporal conv + residual
    [Optional] SpatialAttention after each block
    Global Average Pool
    FC Classifier             -- 4 compensation classes

Reference:
    Yan et al. (2018) "Spatial Temporal Graph Convolutional Networks
    for Skeleton-Based Action Recognition." AAAI.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys, os

sys.path.append(os.path.dirname(__file__))
from utils import build_adjacency_matrix, NUM_JOINTS


# ── Graph Convolution Layer ───────────────────────────────────────────────────

class GraphConv(nn.Module):
    """
    Single-partition graph convolution.
    Computes: H' = A_hat · H · W
    """
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.register_buffer("A", torch.FloatTensor(A))
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # x: (B, C, T, V)
        x = torch.einsum("bctv,vw->bctw", x, self.A)
        x = self.conv(x)       # (B, C_out, T, V)
        x = self.bn(x)
        return x


# ── Spatial Attention Module ──────────────────────────────────────────────────

class SpatialAttention(nn.Module):
    """
    Learns per-joint attention weights from global average-pooled features.

    For each sample, computes a soft attention score per joint (V=25),
    allowing the model to focus on clinically relevant joints:
        - ShoulderElev  --> ShoulderLeft/Right (joints 4, 8)
        - TrunkRotation --> SpineMid, SpineShoulder (joints 1, 20)
        - TrunkLean     --> SpineBase, HipLeft/Right (joints 0, 12, 16)

    Operation:
        gap    = mean(x, dim=[C, T])       (B, V)
        attn   = softmax(W * gap + b)      (B, V)   learnable linear
        output = x * attn[:, None, None, :]  (B, C, T, V)

    The attention weights can be extracted for visualization to produce
    joint importance heatmaps for the paper.
    """
    def __init__(self, num_joints=NUM_JOINTS):
        super().__init__()
        self.fc = nn.Linear(num_joints, num_joints)
        # Initialize to uniform attention (identity-like start)
        nn.init.constant_(self.fc.weight, 1.0 / num_joints)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # x: (B, C, T, V)
        # Global average pool over channels AND time -> per-joint signal
        gap  = x.mean(dim=[1, 2])                        # (B, V)
        attn = torch.softmax(self.fc(gap), dim=-1)       # (B, V)  sums to 1
        # Scale each joint's features by its attention weight
        out  = x * attn.unsqueeze(1).unsqueeze(2)        # (B, C, T, V)
        return out, attn                                  # return attn for viz


# ── ST-GCN Block ─────────────────────────────────────────────────────────────

class STGCNBlock(nn.Module):
    """
    One Spatio-Temporal GCN block:
        1. Spatial Graph Conv  -- mixes joint features via adjacency
        2. Temporal Conv       -- 1D conv along the time dimension
        3. Residual connection -- skip connect if channels change
        4. Dropout + ReLU
    """
    def __init__(self, in_channels, out_channels, A,
                 temporal_kernel=9, stride=1, dropout=0.3):
        super().__init__()
        pad = (temporal_kernel - 1) // 2

        self.gcn = GraphConv(in_channels, out_channels, A)

        self.tcn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels,
                      kernel_size=(temporal_kernel, 1),
                      stride=(stride, 1),
                      padding=(pad, 0),
                      bias=False),
            nn.BatchNorm2d(out_channels),
        )

        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self.dropout = nn.Dropout(dropout)
        self.relu    = nn.ReLU(inplace=True)

    def forward(self, x):
        res = self.residual(x)
        x   = self.gcn(x)
        x   = self.tcn(x)
        x   = self.relu(x + res)
        x   = self.dropout(x)
        return x


# ── Full ST-GCN Model ─────────────────────────────────────────────────────────

class STGCN(nn.Module):
    """
    Full ST-GCN for multi-class compensation detection.

    Input:  (B, C_in, T, V)  e.g. (B, 9, 64, 25)
    Output: (B, num_classes)  e.g. (B, 4)

    Architecture:
        Block 0: C_in → 64   (stem)
        Block 1: 64   → 64   [+ SpatialAttention if use_attention=True]
        Block 2: 64   → 128  (stride-2 temporal downsample)
                             [+ SpatialAttention if use_attention=True]
        Block 3: 128  → 128
        Global Average Pool over T and V
        Dropout -> FC -> num_classes

    Args:
        use_attention (bool): If True, inserts SpatialAttention after
                              blocks 1 and 2 (the higher-level blocks).
                              Default: False (backward compatible).
    """
    def __init__(self, in_channels=6, num_classes=4,
                 num_joints=NUM_JOINTS, dropout=0.3,
                 use_attention=False):
        super().__init__()

        A = build_adjacency_matrix(num_joints)

        self.blocks = nn.ModuleList([
            STGCNBlock(in_channels, 64,  A, dropout=dropout),          # 0: stem
            STGCNBlock(64,          64,  A, dropout=dropout),          # 1
            STGCNBlock(64,          128, A, stride=2, dropout=dropout), # 2: downsample
            STGCNBlock(128,         128, A, dropout=dropout),          # 3
        ])

        self.use_attention = use_attention
        if use_attention:
            # Attention after block 1 (64-ch) and block 2 (128-ch)
            self.attn1 = SpatialAttention(num_joints)
            self.attn2 = SpatialAttention(num_joints)

        self.global_pool = nn.AdaptiveAvgPool2d(1)   # -> (B, 128, 1, 1)
        self.dropout     = nn.Dropout(dropout)
        self.fc          = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, C, T, V)
        x = self.blocks[0](x)   # stem

        x = self.blocks[1](x)
        if self.use_attention:
            x, _ = self.attn1(x)

        x = self.blocks[2](x)   # stride-2 downsample
        if self.use_attention:
            x, _ = self.attn2(x)

        x = self.blocks[3](x)

        x = self.global_pool(x)          # (B, 128, 1, 1)
        x = x.view(x.size(0), -1)       # (B, 128)
        x = self.dropout(x)
        return self.fc(x)                # (B, num_classes)

    def forward_with_attention(self, x):
        """
        Like forward(), but also returns attention weight tensors
        from each SpatialAttention module for visualization.

        Returns:
            logits  : (B, num_classes)
            attn1   : (B, V) -- attention weights after block 1
            attn2   : (B, V) -- attention weights after block 2
        """
        if not self.use_attention:
            raise ValueError("Model was built without use_attention=True.")

        x = self.blocks[0](x)

        x = self.blocks[1](x)
        x, a1 = self.attn1(x)

        x = self.blocks[2](x)
        x, a2 = self.attn2(x)

        x = self.blocks[3](x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x), a1, a2

    def get_feature_embedding(self, x):
        """
        Returns the 128-d feature vector before the classifier.
        Used by the LLM feedback engine.
        """
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return x   # (B, 128)


# ── Quick Model Summary ───────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Without Attention ===")
    model = STGCN(in_channels=9, num_classes=4)
    dummy = torch.randn(4, 9, 64, 25)
    out   = model(dummy)
    total = sum(p.numel() for p in model.parameters())
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")
    print(f"Params : {total:,}")

    print("\n=== With Spatial Attention ===")
    model_attn = STGCN(in_channels=9, num_classes=4, use_attention=True)
    out2, a1, a2 = model_attn.forward_with_attention(dummy)
    total2 = sum(p.numel() for p in model_attn.parameters())
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out2.shape}")
    print(f"Attn1  : {a1.shape}  (B, V=25 joint weights)")
    print(f"Attn2  : {a2.shape}  (B, V=25 joint weights)")
    print(f"Params : {total2:,}  (+{total2-total:,} for attention)")
