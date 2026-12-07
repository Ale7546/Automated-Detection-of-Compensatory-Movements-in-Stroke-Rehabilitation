"""
msgcn.py  --  Multi-stream ST-GCN for TRSP (journal model, step 2).

Everything here starts from raw joint *positions* (B, 3, T, V) so that the
same code serves TRSP and NTU RGB+D pretraining:

    prepare_positions()   per-window, label-free normalisation (numpy, once):
                          SpineBase centring, body-size scaling, optional
                          hip-based view alignment
    BatchAugment          on-the-fly augmentation on the GPU (rotation,
                          scaling, jitter, temporal crop-resize)
    make_streams()        joint / bone / joint-motion / bone-motion streams
    MSGCN                 ST-GCN with spatial-partition graph + learnable
                          (adaptive) adjacency, input BatchNorm, and three
                          ways to fuse the streams:
                            "early"  concatenate channels, one network
                            "mib"    one input branch per stream, fused after
                                     the stem (EfficientGCN-style, ~1.3x cost)
                            "late"   one full network per stream, softmax
                                     averaged (2s-AGCN-style, ~Sx cost)
                          and two heads:
                            "gap"         global average pool + FC
                            "class_attn"  per-class joint attention pooling,
                                          so each class gets its own joint
                                          importance map (interpretable)

References: Yan et al. 2018 (ST-GCN, spatial partitioning); Shi et al. 2019
(2s-AGCN, adaptive graph, bone stream); Song et al. 2022 (EfficientGCN,
multiple input branches); Zhu & Wu 2021 (CSRA, class-specific attention).
"""

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))
from utils import EDGES, JOINT_PARENTS, NUM_JOINTS  # noqa: E402

SPINE_BASE, SPINE_SHOULDER, HIP_LEFT, HIP_RIGHT = 0, 20, 12, 16
STREAM_NAMES = ("joint", "bone", "joint_motion", "bone_motion")


# ── Label-free per-window normalisation (numpy) ───────────────────────────────
def prepare_positions(P, scale_norm=True, view_align="none", eps=1e-6):
    """
    P: (N, T, V, 3) joint positions.  Returns float32 array, same shape.

    - centre on SpineBase per frame
    - scale_norm: divide by the window's mean SpineBase->SpineShoulder length,
      so subjects of different size (and datasets in different units, e.g.
      TRSP vs NTU metres) end up on the same scale
    - view_align="hips": rotate about the vertical (Y) axis so the window's
      mean HipLeft->HipRight vector points along +X. Shoulder/trunk motion
      relative to the pelvis (trunk rotation, lean) is kept; camera yaw is not.
    """
    P = np.asarray(P, dtype=np.float32)
    P = P - P[:, :, SPINE_BASE:SPINE_BASE + 1, :]
    if scale_norm:
        spine = np.linalg.norm(P[:, :, SPINE_SHOULDER, :], axis=-1)      # (N, T)
        s = np.maximum(spine.mean(axis=1), eps)                           # (N,)
        P = P / s[:, None, None, None]
    if view_align == "hips":
        h = (P[:, :, HIP_RIGHT, :] - P[:, :, HIP_LEFT, :]).mean(axis=1)    # (N, 3)
        ang = np.arctan2(h[:, 2], h[:, 0])                                # angle in XZ plane
        c, s_ = np.cos(ang), np.sin(ang)
        # rotation about Y by +ang maps (hx, hz) -> (|h|, 0)
        R = np.zeros((len(P), 3, 3), dtype=np.float32)
        R[:, 0, 0], R[:, 0, 2] = c, s_
        R[:, 1, 1] = 1.0
        R[:, 2, 0], R[:, 2, 2] = -s_, c
        P = np.einsum("nij,ntvj->ntvi", R, P).astype(np.float32)
    elif view_align != "none":
        raise ValueError(f"unknown view_align {view_align!r}")
    return P


# ── Streams (torch) ───────────────────────────────────────────────────────────
_PARENTS = torch.tensor(JOINT_PARENTS, dtype=torch.long)


def _motion(x):
    # x: (B, C, T, V); forward difference, last frame repeated as zero motion
    m = torch.zeros_like(x)
    m[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    return m


def make_streams(pos, names):
    """pos: (B, 3, T, V) -> list of (B, 3, T, V) tensors, one per stream name."""
    bone = None
    out = []
    for n in names:
        if n in ("bone", "bone_motion") and bone is None:
            bone = pos - pos[..., _PARENTS.to(pos.device)]
        if n == "joint":
            out.append(pos)
        elif n == "bone":
            out.append(bone)
        elif n == "joint_motion":
            out.append(_motion(pos))
        elif n == "bone_motion":
            out.append(_motion(bone))
        else:
            raise ValueError(f"unknown stream {n!r}; choose from {STREAM_NAMES}")
    return out


# ── On-the-fly augmentation (torch, on device) ────────────────────────────────
class BatchAugment:
    """
    Augments a batch of positions (B, 3, T, V) in place of a fixed offline copy.
    Each sample is augmented with probability p_minority (classes != 0) or
    p_correct (class 0). Keep the two equal: if one class is augmented more
    often, "looks augmented" becomes a label shortcut (the s2 screen picked
    its epoch-1 checkpoint on most folds with 0.5 vs 1.0).
    Uses torch's global RNG (seeded per fold).
    """

    def __init__(self, p_correct=0.8, p_minority=0.8, rot_deg=(5.0, 15.0, 5.0),
                 scale=0.1, jitter=0.01, time_crop=0.85):
        self.p_correct, self.p_minority = p_correct, p_minority
        self.rot = [math.radians(a) for a in rot_deg]
        self.scale, self.jitter, self.time_crop = scale, jitter, time_crop

    @staticmethod
    def _rot(axis, a):
        c, s = torch.cos(a), torch.sin(a)
        o, z = torch.ones_like(a), torch.zeros_like(a)
        if axis == 0:
            m = [o, z, z, z, c, -s, z, s, c]
        elif axis == 1:
            m = [c, z, s, z, o, z, -s, z, c]
        else:
            m = [c, -s, z, s, c, z, z, z, o]
        return torch.stack(m, dim=-1).view(-1, 3, 3)

    def __call__(self, pos, y):
        B, C, T, V = pos.shape
        dev = pos.device
        p = torch.where(y == 0, torch.full_like(y, 0, dtype=torch.float32) + self.p_correct,
                        torch.full_like(y, 0, dtype=torch.float32) + self.p_minority)
        on = (torch.rand(B, device=dev) < p)
        if not on.any():
            return pos
        x = pos[on]
        n = x.shape[0]
        R = torch.eye(3, device=dev).expand(n, 3, 3)
        for axis, lim in enumerate(self.rot):
            if lim > 0:
                a = (torch.rand(n, device=dev) * 2 - 1) * lim
                R = self._rot(axis, a) @ R
        if self.scale > 0:
            sc = 1 + (torch.rand(n, 3, device=dev) * 2 - 1) * self.scale
            R = sc.unsqueeze(-1) * R
        x = torch.einsum("nij,njtv->nitv", R, x)
        if self.time_crop < 1.0:
            # random crop of length L in [time_crop*T, T], linearly resampled to T
            # (vectorised over the batch; same as F.interpolate align_corners=True)
            L = ((self.time_crop + torch.rand(n, device=dev) * (1 - self.time_crop)) * T
                 ).long().clamp(2, T)
            st = (torch.rand(n, device=dev) * (T - L + 1).float()).long()
            t = torch.arange(T, device=dev, dtype=torch.float32)
            src = st[:, None].float() + t[None] * (L[:, None].float() - 1) / (T - 1)
            lo = src.floor().long().clamp(0, T - 1)
            hi = (lo + 1).clamp(max=T - 1)
            hi = torch.minimum(hi, (st + L - 1)[:, None])
            w = (src - lo.float()).view(n, 1, T, 1)
            idx = lambda i: i.view(n, 1, T, 1).expand(n, 3, T, V)
            x = torch.gather(x, 2, idx(lo)) * (1 - w) + torch.gather(x, 2, idx(hi)) * w
        if self.jitter > 0:
            # one offset per (sample, axis, joint), constant over time: i.i.d.
            # per-frame noise would show up as fake motion in the motion streams
            x = x + torch.randn(n, C, 1, V, device=dev) * self.jitter
        pos = pos.clone()
        pos[on] = x
        return pos


# ── Graph ─────────────────────────────────────────────────────────────────────
def _hop_distance(V, edges):
    A = np.zeros((V, V))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    dist = np.full((V, V), np.inf)
    np.fill_diagonal(dist, 0)
    reach = np.eye(V)
    for d in range(1, V):
        reach = np.minimum(1, reach @ (A + np.eye(V)))
        dist[(reach > 0) & np.isinf(dist)] = d
    return dist


def build_graph(partition="spatial", V=NUM_JOINTS, edges=EDGES, center=SPINE_SHOULDER):
    """
    Returns A: (K, V, V), column-normalised like the original ST-GCN.
      "uniform": K=1, neighbours incl. self
      "spatial": K=3, root / centripetal / centrifugal subsets (Yan et al. 2018)
    """
    adj = np.eye(V)
    for i, j in edges:
        adj[i, j] = adj[j, i] = 1
    deg = adj.sum(0)
    norm = adj / deg[None, :]                      # A D^-1
    if partition == "uniform":
        return norm[None].astype(np.float32)
    if partition != "spatial":
        raise ValueError(partition)
    d = _hop_distance(V, edges)[:, center]
    A = np.zeros((3, V, V), dtype=np.float32)
    for i in range(V):
        for j in range(V):
            if adj[j, i] == 0:
                continue
            if d[j] == d[i]:
                A[0, j, i] = norm[j, i]
            elif d[j] < d[i]:
                A[1, j, i] = norm[j, i]
            else:
                A[2, j, i] = norm[j, i]
    return A


# ── Layers ────────────────────────────────────────────────────────────────────
class AdaptiveGraphConv(nn.Module):
    """Sum over partitions k of  (A_k + B_k) applied over joints, then 1x1 conv.
    B_k is learnable and starts at zero (2s-AGCN 'B' matrix)."""

    def __init__(self, cin, cout, A, adaptive=True):
        super().__init__()
        self.K = A.shape[0]
        self.register_buffer("A", torch.as_tensor(A))
        self.B = nn.Parameter(torch.zeros_like(self.A)) if adaptive else None
        self.conv = nn.Conv2d(cin, cout * self.K, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.cout = cout

    def forward(self, x):
        A = self.A if self.B is None else self.A + self.B
        B_, _, T, V = x.shape
        x = self.conv(x).view(B_, self.K, self.cout, T, V)
        x = torch.einsum("bkctv,kvw->bctw", x, A)
        return self.bn(x)


class Block(nn.Module):
    def __init__(self, cin, cout, A, adaptive=True, stride=1, dropout=0.3, kt=9):
        super().__init__()
        self.gcn = AdaptiveGraphConv(cin, cout, A, adaptive)
        self.tcn = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (kt, 1), (stride, 1), ((kt - 1) // 2, 0), bias=False),
            nn.BatchNorm2d(cout),
        )
        if cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1), bias=False),
                                     nn.BatchNorm2d(cout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(F.relu(self.tcn(self.gcn(x)) + self.res(x)))


class InputBN(nn.Module):
    """ST-GCN's data_bn: BatchNorm over (channel, joint) pairs."""

    def __init__(self, c, V):
        super().__init__()
        self.bn = nn.BatchNorm1d(c * V)

    def forward(self, x):
        B, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, V * C, T)
        x = self.bn(x)
        return x.view(B, V, C, T).permute(0, 2, 3, 1).contiguous()


class ClassAttnHead(nn.Module):
    """
    Per-class joint attention pooling.  Features h: (B, C, T, V) -> pool T ->
    (B, C, V). For class k: a_k = softmax_v(w_k . h_v), f_k = sum_v a_kv h_v,
    logit_k = u_k . f_k.  A GAP+FC logit is added for a stable start (CSRA).
    Returns logits and the (B, K, V) attention maps.
    """

    def __init__(self, c, num_classes, dropout):
        super().__init__()
        self.score = nn.Conv1d(c, num_classes, 1, bias=False)
        self.u = nn.Parameter(torch.randn(num_classes, c) * c ** -0.5)
        self.fc = nn.Linear(c, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        h = h.mean(dim=2)                                   # (B, C, V)
        a = torch.softmax(self.score(h), dim=-1)            # (B, K, V)
        f = torch.einsum("bkv,bcv->bkc", a, h)              # (B, K, C)
        logits = (self.drop(f) * self.u).sum(-1) + self.fc(self.drop(h.mean(-1)))
        return logits, a


class GAPHead(nn.Module):
    def __init__(self, c, num_classes, dropout):
        super().__init__()
        self.fc = nn.Linear(c, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        return self.fc(self.drop(h.mean(dim=(2, 3)))), None


class Backbone(nn.Module):
    """Stem(s) + 3 shared blocks: (S branches x c_in) -> 64 -> 64 -> 128/2 -> 128."""

    def __init__(self, branch_channels, A, adaptive, dropout, V, widths=(64, 64, 128, 128)):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.branches = nn.ModuleList(
            nn.Sequential(InputBN(c, V), Block(c, w0, A, adaptive, dropout=dropout))
            for c in branch_channels)
        cat = w0 * len(branch_channels)
        self.trunk = nn.Sequential(
            Block(cat, w1, A, adaptive, dropout=dropout),
            Block(w1, w2, A, adaptive, stride=2, dropout=dropout),
            Block(w2, w3, A, adaptive, dropout=dropout),
        )
        self.out_channels = w3

    def forward(self, xs):
        return self.trunk(torch.cat([b(x) for b, x in zip(self.branches, xs)], dim=1))


class MSGCN(nn.Module):
    """
    Input: positions (B, 3, T, V). Output: logits (B, K), or (B, S, K) per
    stream in training mode with fusion="late" (see `stream_logits`).
    """

    def __init__(self, num_classes=4, streams=STREAM_NAMES, fusion="mib",
                 partition="spatial", adaptive=True, head="gap", dropout=0.3,
                 V=NUM_JOINTS):
        super().__init__()
        self.streams, self.fusion = list(streams), fusion
        A = build_graph(partition, V)
        S = len(self.streams)
        Head = {"gap": GAPHead, "class_attn": ClassAttnHead}[head]
        if fusion == "early":
            nets = [Backbone([3 * S], A, adaptive, dropout, V)]
        elif fusion == "mib":
            nets = [Backbone([3] * S, A, adaptive, dropout, V)]
        elif fusion == "late":
            nets = [Backbone([3], A, adaptive, dropout, V) for _ in range(S)]
        else:
            raise ValueError(fusion)
        self.nets = nn.ModuleList(nets)
        self.heads = nn.ModuleList(Head(n.out_channels, num_classes, dropout) for n in nets)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _run(self, pos):
        xs = make_streams(pos, self.streams)
        if self.fusion == "early":
            xs = [torch.cat(xs, dim=1)]
            groups = [xs]
        elif self.fusion == "mib":
            groups = [xs]
        else:
            groups = [[x] for x in xs]
        logits, maps = [], []
        for net, head, g in zip(self.nets, self.heads, groups):
            lg, a = head(net(g))
            logits.append(lg)
            maps.append(a)
        return logits, maps

    def stream_logits(self, pos):
        """List of (B, K) logits, one per network (1 unless fusion='late')."""
        return self._run(pos)[0]

    def forward(self, pos):
        logits, _ = self._run(pos)
        if len(logits) == 1:
            return logits[0]
        # late fusion: average probabilities, return log-probs as "logits"
        p = torch.stack([torch.softmax(l, -1) for l in logits]).mean(0)
        return torch.log(p.clamp_min(1e-8))

    def forward_with_maps(self, pos):
        logits, maps = self._run(pos)
        out = logits[0] if len(logits) == 1 else torch.log(
            torch.stack([torch.softmax(l, -1) for l in logits]).mean(0).clamp_min(1e-8))
        maps = [m for m in maps if m is not None]
        cls_attn = torch.stack(maps).mean(0) if maps else None
        return out, cls_attn

    def classifier_keys(self):
        return [k for k in self.state_dict() if k.startswith("heads.")]


def load_pretrained(model, path, skip_head=True):
    """Copy every pretrained tensor whose name and shape match; skip the heads."""
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("model", sd)
    own = model.state_dict()
    keep = {k: v for k, v in sd.items()
            if k in own and own[k].shape == v.shape and not (skip_head and k.startswith("heads."))}
    model.load_state_dict(keep, strict=False)
    return len(keep), len([k for k in own if not k.startswith("heads.")])


if __name__ == "__main__":
    for fusion in ("early", "mib", "late"):
        for head in ("gap", "class_attn"):
            m = MSGCN(fusion=fusion, head=head)
            x = torch.randn(4, 3, 64, NUM_JOINTS)
            out, a = m.forward_with_maps(x)
            n = sum(p.numel() for p in m.parameters())
            print(f"{fusion:5s} {head:10s} out={tuple(out.shape)} "
                  f"attn={None if a is None else tuple(a.shape)} params={n:,}")
