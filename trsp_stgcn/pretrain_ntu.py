"""
pretrain_ntu.py  --  Pretrain the multi-stream ST-GCN on NTU RGB+D, then
fine-tune on TRSP with run_loso.py ("pretrained": <path> in the config).

NTU RGB+D and TRSP are both recorded with Kinect v2 (25 joints, same joint
order, 30 fps), so the backbone transfers without any joint remapping. Both
datasets go through the same prepare_positions() (SpineBase centring and
body-size scaling), which also removes the unit difference (NTU is in metres,
TRSP is not).

Data: the PYSKL 3D skeleton pickle, e.g. ntu60_3danno.pkl
(https://github.com/kennymckormick/pyskl/blob/main/tools/data/README.md).
NTU RGB+D is released for academic use under the ROSE Lab licence; request
access at https://rose1.ntu.edu.sg/dataset/actionRecognition/ and cite
Shahroudy et al. 2016 (and Liu et al. 2019 for NTU-120).

Usage (from the repo root):
    python trsp_stgcn/pretrain_ntu.py --pkl ntu60_3danno.pkl \
        --config trsp_stgcn/configs/s3_class_attn.json --out ntu_pretrain
    # smoke test
    python trsp_stgcn/pretrain_ntu.py --pkl ntu60_3danno.pkl \
        --config trsp_stgcn/configs/s3_class_attn.json --epochs 1 --limit 2000

Writes <out>/msgcn_ntu60.pt (model weights + config + val accuracy) and
<out>/pretrain_log.json. Only the backbone is reused for TRSP; the 60-class
head is dropped.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_loso import DEFAULTS, set_seed            # noqa: E402
from src.msgcn import MSGCN, BatchAugment, prepare_positions  # noqa: E402

T_WIN = 64


class NTUWindows(Dataset):
    """One random (train) or centred (val) 64-frame window per sequence,
    first person only, normalised exactly like TRSP."""

    def __init__(self, annos, train, scale_norm, view_align):
        self.seqs = [a["keypoint"][0, :a.get("total_frames", a["keypoint"].shape[1])]
                     .astype(np.float32) for a in annos]
        self.labels = np.array([a["label"] for a in annos], dtype=np.int64)
        self.train, self.scale_norm, self.view_align = train, scale_norm, view_align

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        s = self.seqs[i]                               # (T, V, 3)
        T = s.shape[0]
        if T >= T_WIN:
            st = np.random.randint(0, T - T_WIN + 1) if self.train else (T - T_WIN) // 2
            w = s[st:st + T_WIN]
        else:                                          # stretch short clips to 64
            idx = np.linspace(0, T - 1, T_WIN)
            lo = np.floor(idx).astype(int)
            hi = np.minimum(lo + 1, T - 1)
            f = (idx - lo)[:, None, None]
            w = s[lo] * (1 - f) + s[hi] * f
        w = prepare_positions(w[None], self.scale_norm, self.view_align)[0]
        return torch.from_numpy(w).permute(2, 0, 1), self.labels[i]   # (3, T, V)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", required=True, help="PYSKL ntu60_3danno.pkl / ntu120_3danno.pkl")
    ap.add_argument("--config", required=True,
                    help="the TRSP config to pretrain for (streams/fusion/graph/scaling)")
    ap.add_argument("--split", default="xsub")
    ap.add_argument("--out", default="ntu_pretrain")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--limit", type=int, help="use only N training sequences (smoke test)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = {**DEFAULTS, **json.load(fh)}
    set_seed(args.seed)
    torch.use_deterministic_algorithms(False)        # speed over bit-exactness here
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)

    with open(args.pkl, "rb") as fh:
        data = pickle.load(fh)
    by_name = {a["frame_dir"]: a for a in data["annotations"]}
    tr = [by_name[n] for n in data["split"][f"{args.split}_train"] if n in by_name]
    va = [by_name[n] for n in data["split"][f"{args.split}_val"] if n in by_name]
    if args.limit:
        rng = np.random.RandomState(args.seed)
        tr = [tr[i] for i in rng.choice(len(tr), min(args.limit, len(tr)), replace=False)]
        va = va[: max(1, args.limit // 4)]
    n_cls = int(max(a["label"] for a in data["annotations"])) + 1
    del data, by_name
    print(f"NTU {args.split}: train={len(tr)} val={len(va)} classes={n_cls} device={device}")

    ds_tr = NTUWindows(tr, True, cfg["scale_norm"], cfg["view_align"])
    ds_va = NTUWindows(va, False, cfg["scale_norm"], cfg["view_align"])
    g = torch.Generator().manual_seed(args.seed)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=True,
                       num_workers=args.workers, generator=g, pin_memory=device.type == "cuda")
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=args.workers)

    model = MSGCN(num_classes=n_cls, streams=cfg["streams"], fusion=cfg["fusion"],
                  partition=cfg["graph"], adaptive=cfg["adaptive_graph"],
                  head=cfg["head"], dropout=cfg["dropout"]).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=5e-4)
    steps = args.epochs * len(dl_tr)
    warm = min(len(dl_tr) * 2, steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else
        0.5 * (1 + np.cos(np.pi * (i - warm) / max(1, steps - warm))))
    aug = BatchAugment(p_correct=0.5, p_minority=0.5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    os.makedirs(args.out, exist_ok=True)
    log, best = [], -1.0
    for ep in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x = aug(x, y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = sum(crit(o.float(), y) for o in model.stream_logits(x))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        model.eval()
        correct = total = 0
        with torch.no_grad(), torch.autocast("cuda", enabled=use_amp):
            for x, y in dl_va:
                p = model(x.to(device)).argmax(1).cpu()
                correct += (p == y).sum().item()
                total += len(y)
        acc = correct / max(total, 1)
        log.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "val_acc": acc,
                    "sec": round(time.time() - t0, 1)})
        print(f"epoch {ep + 1:3d}/{args.epochs}  loss {tot / max(n, 1):.3f}  "
              f"val top-1 {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "config": cfg, "ntu_classes": n_cls,
                        "split": args.split, "epoch": ep + 1, "val_acc": acc},
                       os.path.join(args.out, f"msgcn_ntu{n_cls}.pt"))
        with open(os.path.join(args.out, "pretrain_log.json"), "w") as fh:
            json.dump(log, fh, indent=2)
    print(f"best NTU {args.split} val top-1 {best:.3f} -> "
          f"{os.path.join(args.out, f'msgcn_ntu{n_cls}.pt')}")


if __name__ == "__main__":
    main()
