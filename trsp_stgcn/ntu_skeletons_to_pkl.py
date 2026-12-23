"""
ntu_skeletons_to_pkl.py  --  Convert the official NTU RGB+D .skeleton files
(ROSE Lab download, e.g. nturgbd_skeletons_s001_to_s017.zip) into the pickle
layout pretrain_ntu.py reads (same layout as PYSKL's ntu60_3danno.pkl):

    {"split": {"xsub_train": [...], "xsub_val": [...],
               "xview_train": [...], "xview_val": [...]},
     "annotations": [{"frame_dir": "S001C001P001R001A001", "label": 0,
                      "keypoint": float32 (1, T, 25, 3), "total_frames": T}, ...]}

Only the 3D camera-space joint positions (x, y, z in metres) are kept. When a
file holds more than one tracked body, the body with the largest motion
(variance of its joints over time, as in the ST-GCN reference code) is kept.
Files with no body at all (the "missing skeletons" listed by the NTU authors)
are skipped and counted.

Usage (from the repo root):
    python trsp_stgcn/ntu_skeletons_to_pkl.py --skeleton-dir <folder with .skeleton files> \
        --out ntu60_skeletons.pkl
"""

import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np

# Cross-subject training subjects (Shahroudy et al. 2016); the other 20 are test.
XSUB_TRAIN = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
XVIEW_TRAIN = {2, 3}           # cameras 2 and 3 train, camera 1 test
NAME = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def read_skeleton(path):
    """Returns (T, 25, 3) float32 for the most active body, or None if empty."""
    with open(path) as fh:
        lines = fh.read().split("\n")
    i = 0
    n_frames = int(lines[i]); i += 1
    bodies = {}                                   # body id -> {frame: (25, 3)}
    for t in range(n_frames):
        n_bodies = int(lines[i]); i += 1
        for _ in range(n_bodies):
            body_id = lines[i].split()[0]; i += 1
            n_joints = int(lines[i]); i += 1
            joints = np.array([[float(v) for v in lines[i + j].split()[:3]]
                               for j in range(n_joints)], dtype=np.float32)
            i += n_joints
            bodies.setdefault(body_id, {})[t] = joints[:25]
    if not bodies:
        return None

    def motion(frames):
        arr = np.stack(list(frames.values()))     # (t, 25, 3)
        return float(arr.var(axis=0).sum()) if len(arr) > 1 else 0.0

    best = max(bodies.values(), key=motion)
    frames = sorted(best)
    first, last = frames[0], frames[-1]
    out = np.zeros((last - first + 1, 25, 3), dtype=np.float32)
    for t in frames:
        out[t - first] = best[t]
    # fill frames where the chosen body was not tracked with the previous pose
    for t in range(1, len(out)):
        if not out[t].any():
            out[t] = out[t - 1]
    return out


def convert(skeleton_dir, max_files=None):
    files = sorted(glob.glob(os.path.join(skeleton_dir, "**", "*.skeleton"), recursive=True))
    if not files:
        sys.exit(f"No .skeleton files under {skeleton_dir}")
    if max_files:
        files = files[:max_files]
    annos, split = [], {k: [] for k in ("xsub_train", "xsub_val", "xview_train", "xview_val")}
    skipped = 0
    for n, path in enumerate(files):
        m = NAME.search(os.path.basename(path))
        if not m:
            skipped += 1
            continue
        _, cam, subj, _, action = map(int, m.groups())
        kp = read_skeleton(path)
        if kp is None or len(kp) < 2:
            skipped += 1
            continue
        name = m.group(0)
        annos.append({"frame_dir": name, "label": action - 1,
                      "keypoint": kp[None], "total_frames": len(kp)})
        split["xsub_train" if subj in XSUB_TRAIN else "xsub_val"].append(name)
        split["xview_train" if cam in XVIEW_TRAIN else "xview_val"].append(name)
        if (n + 1) % 5000 == 0:
            print(f"  {n + 1}/{len(files)} files", flush=True)
    print(f"converted {len(annos)} sequences, skipped {skipped} (empty or unnamed); "
          f"classes {len({a['label'] for a in annos})}; "
          f"xsub train/val {len(split['xsub_train'])}/{len(split['xsub_val'])}")
    return {"split": split, "annotations": annos}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skeleton-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-files", type=int, help="convert only the first N files (test)")
    args = ap.parse_args()
    data = convert(args.skeleton_dir, args.max_files)
    with open(args.out, "wb") as fh:
        pickle.dump(data, fh, protocol=4)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
