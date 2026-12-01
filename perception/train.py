r"""Fine-tune SegFormer-B0 (pre-trained on Cityscapes) to find road, ego lane and lane markings.

Train the two models (run from the snowdrive folder, with CARLA closed or small):
    python -m perception.train --snow none   --out models\\baseline
    python -m perception.train --snow random --out models\\snow

Continue training the snow model with extra corner data (several data folders, the extra one repeated):
    python -m perception.train --snow random --init models\\snow --data C:\\Pulsemo\\data\\raw,C:\\Pulsemo\\data\\bends
        --extra-repeat 3 --epochs 3 --lr 6e-5 --out models\\snow_bends      (all on one line)

Add the "roadside" class (guardrails, poles, signs, kerbs...) to the snow + corners model:
    python -m perception.train --classes 5 --snow random --init models\snow_bends
        --data C:\Pulsemo\data\raw,C:\Pulsemo\data\bends --extra-repeat 3 --epochs 3 --lr 1e-4
        --out models\snow_roadside      (all on one line)

Compare them on the held-out town at every snow level:
    python -m perception.train --eval-only --out models\\baseline
    python -m perception.train --eval-only --out models\\snow
"""
import argparse
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from perception.dataset import SnowRoadDataset, read_ids
from sim.snow import PRESETS

PRETRAINED = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
CLASS_NAMES = ["background", "road", "ego_lane", "lane_marking", "roadside"]
CLASS_WEIGHTS = [1.0, 1.0, 1.5, 3.0, 1.5]   # lane markings are thin -> weigh them more
VIS_COLORS = np.array([[0, 0, 0], [128, 64, 128], [0, 200, 0], [0, 255, 255], [0, 140, 255]], np.uint8)


def load_model(path_or_name, num_labels=None):
    """num_labels=None: load a saved model exactly as trained. A number: (re)build the output layer for that
    many classes (used when starting from Cityscapes or from a model with fewer classes)."""
    from transformers import SegformerForSemanticSegmentation
    if num_labels is None:
        return SegformerForSemanticSegmentation.from_pretrained(path_or_name)
    names = CLASS_NAMES[:num_labels]
    return SegformerForSemanticSegmentation.from_pretrained(
        path_or_name,
        num_labels=num_labels,
        id2label={i: n for i, n in enumerate(names)},
        label2id={n: i for i, n in enumerate(names)},
        ignore_mismatched_sizes=True,
    )


def forward_logits(model, x, size):
    """SegFormer predicts at 1/4 resolution; upsample to the label size."""
    logits = model(pixel_values=x).logits
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(model, root, ids, device, levels, batch=16, workers=2, max_images=400):
    """IoU per class at each snow level on the given (held-out) images."""
    model.eval()
    nc = model.config.num_labels
    ids = ids[:: max(1, len(ids) // max_images)]
    results = {}
    for name, level in levels.items():
        ds = SnowRoadDataset(root, ids, snow=level, augment=False, seed=123, num_classes=nc)
        dl = DataLoader(ds, batch_size=batch, num_workers=workers)
        inter = np.zeros(nc)
        union = np.zeros(nc)
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = forward_logits(model, x, y.shape[-2:]).argmax(1)
            for c in range(nc):
                p, t = pred == c, y == c
                inter[c] += (p & t).sum().item()
                union[c] += (p | t).sum().item()
        results[name] = inter / np.maximum(union, 1)
    model.train()
    return results


def print_results(results):
    nc = len(next(iter(results.values())))
    print(f"{'snow':>8} | " + " | ".join(f"{n:>12}" for n in CLASS_NAMES[1:nc]))
    for name, iou in results.items():
        print(f"{name:>8} | " + " | ".join(f"{v * 100:11.1f}%" for v in iou[1:]))


def save_preview(model, ds, device, path, n=4):
    """Save a picture: snowy input | predicted classes, for a few validation images."""
    model.eval()
    rows = []
    with torch.no_grad():
        for i in np.linspace(0, len(ds) - 1, n).astype(int):
            x, y = ds[i]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = forward_logits(model, x[None].to(device), y.shape).argmax(1)[0].cpu().numpy()
            img = (x.numpy().transpose(1, 2, 0) * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
            img = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(img, 0.5, VIS_COLORS[pred], 0.5, 0)
            rows.append(np.hstack([img, overlay]))
    cv2.imwrite(path, np.vstack(rows))
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Pulsemo\data\raw", help="data folder(s), comma-separated")
    ap.add_argument("--init", default=None, help="start from this trained model instead of the Cityscapes one")
    ap.add_argument("--extra-repeat", type=int, default=1, help="repeat the 2nd+ data folders N times")
    ap.add_argument("--out", required=True, help="folder to save the model, e.g. models\\snow")
    ap.add_argument("--snow", default="random", help="'none' (baseline) or 'random' (snow model)")
    ap.add_argument("--val-town", default="Town02")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--classes", type=int, default=4, choices=[4, 5], help="5 = also learn 'roadside'")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (slow!)")
    os.makedirs(args.out, exist_ok=True)

    roots = [r.strip() for r in args.data.split(",") if r.strip()]
    train_ids, val_ids = [], []
    for k, root in enumerate(roots):
        tr = [(root, i) for i in read_ids(root, exclude_towns={args.val_town})]
        train_ids += tr * (args.extra_repeat if k > 0 else 1)
        val_ids += [(root, i) for i in read_ids(root, towns={args.val_town})]
        print(f"  {root}: {len(tr)} training images" + (f" (x{args.extra_repeat})" if k > 0 else ""))
    args.data = roots[0]
    print(f"train images: {len(train_ids)}   held-out ({args.val_town}) images: {len(val_ids)}")
    if not val_ids:
        print("WARNING: no held-out town images; using 5% of training images for evaluation.")
        val_ids, train_ids = train_ids[::20], [t for k, t in enumerate(train_ids) if k % 20]

    if args.eval_only:
        model = load_model(args.out).to(device)
        print_results(evaluate(model, args.data, val_ids, device, PRESETS, workers=args.workers))
        return

    model = load_model(args.init or PRETRAINED, num_labels=args.classes)
    if args.init:
        print("continuing from", args.init)
        old = load_model(args.init)                       # keep what it already learned for the old classes
        n_old = old.config.num_labels
        if n_old < args.classes:
            with torch.no_grad():
                model.decode_head.classifier.weight[:n_old] = old.decode_head.classifier.weight
                model.decode_head.classifier.bias[:n_old] = old.decode_head.classifier.bias
            print(f"kept the trained output for {n_old} classes, added {args.classes - n_old} new")
        del old
    model = model.to(device)
    model.train()

    ds = SnowRoadDataset(args.data, train_ids, snow=args.snow, augment=True, num_classes=args.classes)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, persistent_workers=args.workers > 0, pin_memory=True)
    preview_ds = SnowRoadDataset(args.data, val_ids, snow=1.0, augment=False, seed=7, num_classes=args.classes)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(dl)
    warmup = min(300, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    weights = torch.tensor(CLASS_WEIGHTS[:args.classes], device=device)

    step, best, t0 = 0, -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = forward_logits(model, x, y.shape[-2:])
                loss = F.cross_entropy(logits.float(), y, weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            running += loss.item()
            if step % 50 == 0:
                el = time.time() - t0
                eta = el / step * (total - step)
                print(f"epoch {epoch}/{args.epochs}  step {step}/{total}  loss {running / 50:.3f}  "
                      f"elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min")
                running = 0.0

        res = evaluate(model, args.data, val_ids, device, PRESETS, workers=args.workers)
        print(f"--- epoch {epoch}: IoU on held-out town {args.val_town}")
        print_results(res)
        score = float(np.mean([r[2] for r in res.values()]))   # mean ego-lane IoU over snow levels
        save_preview(model, preview_ds, device, os.path.join(args.out, f"preview_epoch{epoch}.jpg"))
        if score > best:
            best = score
            model.save_pretrained(args.out)
            print(f"saved model to {args.out} (mean ego-lane IoU {score * 100:.1f}%)")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best mean ego-lane IoU {best * 100:.1f}%")


if __name__ == "__main__":
    main()
