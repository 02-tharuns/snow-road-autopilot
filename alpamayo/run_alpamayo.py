"""Step 2 (WSL / Linux, Python 3.12, inside the alpamayo2-edge environment): run NVIDIA Alpamayo 2 Edge
on every recorded query and save its planned path (and reasoning text).

    python run_alpamayo.py --rec /mnt/c/Pulsemo/alpamayo_rec
    python run_alpamayo.py --rec /mnt/c/Pulsemo/alpamayo_rec --limit 1      # quick test on one query

Close CARLA first: Alpamayo needs nearly all of the 8 GB GPU.
Output: <rec>/alpamayo_results.json  (path in Alpamayo's frame: x forward, y LEFT, metres, 64 points 0.1..6.4 s)
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from PIL import Image

REVISION = "f8951d095de3589b3face1dec3f4394c8ecedb38"


def build_sample(qdir):
    q = json.load(open(os.path.join(qdir, "query.json")))
    frames, cams, stamps = [], [], []
    for im in q["images"]:
        rgb = np.asarray(Image.open(os.path.join(qdir, im["file"])).convert("RGB"))     # H, W, 3 uint8 RGB
        frames.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())             # 3, H, W
        cams.append(im["camera"])
        stamps.append(im["timestamp_us"])
    data = {
        "image_frames": torch.stack(frames)[:, None].contiguous(),                      # [22, 1, 3, H, W]
        "camera_indices": torch.tensor(cams, dtype=torch.int64),
        "absolute_timestamps": torch.tensor(stamps, dtype=torch.int64),
        "ego_history_xyz": torch.tensor(q["ego_history_xyz"], dtype=torch.float32)[None],  # [1, 20, 3]
        "ego_history_rot": torch.tensor(q["ego_history_rot"], dtype=torch.float32)[None],  # [1, 20, 3, 3]
        "nav_text": [q["nav_text"]],
    }
    return q, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True, help="recording folder (from alpamayo/record.py)")
    ap.add_argument("--model-id", default="nvidia/Alpamayo2-Edge")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries (0 = all)")
    ap.add_argument("--every", type=int, default=1, help="use every N-th query (to save time)")
    ap.add_argument("--max-gen", type=int, default=256, help="max reasoning tokens (lower = faster)")
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()

    from alpamayo2_edge.checkpoint import load_model
    from alpamayo2_edge.helper import prepare_model_inputs, to_device

    print("loading Alpamayo 2 Edge ...")
    model, _ = load_model(args.model_id, device="cuda", dtype="bfloat16", revision=args.revision)
    print(f"loaded; GPU memory in use: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    out_path = os.path.join(args.rec, "alpamayo_results.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    qdirs = sorted(glob.glob(os.path.join(args.rec, "queries", "*")))[:: args.every]
    if args.limit:
        qdirs = qdirs[: args.limit]

    for i, qdir in enumerate(qdirs, 1):
        key = os.path.basename(qdir)
        if key in results:
            continue
        q, data = build_sample(qdir)
        if i == 1:
            print("first sample:", {k: tuple(v.shape) for k, v in data.items() if torch.is_tensor(v)})
            print("ego history (should run from about (-v*1.9, 0) to (0, 0), x forward):",
                  np.round(np.array(q["ego_history_xyz"])[[0, 10, 19]], 2).tolist())
        t0 = time.time()
        prepared = to_device(prepare_model_inputs(data, model.config, model.tokenizer), device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, rot, _, extra = model.sample_trajectories_from_data(
                prepared, num_traj_sets=1, num_traj_samples=1, top_p=0.98, top_k=None, temperature=0.6,
                max_generation_length=args.max_gen,
                diffusion_kwargs={"inference_step": 10, "generator": gen}, return_extra=True)
        path = xyz[0, 0, 0].float().cpu().numpy()                     # [64, 3], x forward, y left
        cot = extra.get("cot") if isinstance(extra, dict) else None
        cot_text = str(np.asarray(cot, dtype=object).reshape(-1)[0]) if cot is not None else ""
        dt = time.time() - t0
        results[key] = dict(tick=q["tick"], path=path.tolist(), reasoning=cot_text, seconds=dt)
        fwd, left = path[-1, 0], path[-1, 1]
        print(f"[{i}/{len(qdirs)}] {key}: {dt:.1f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
              f"after 6.4 s: {fwd:.1f} m forward, {abs(left):.1f} m {'left' if left >= 0 else 'right'}")
        if i == 1:
            print("reasoning:", cot_text[:300])
        json.dump(results, open(out_path, "w"))                       # save as we go (safe to stop)
    print(f"saved {len(results)} predictions to {out_path}")


if __name__ == "__main__":
    main()
