"""Generate training-only 5-teacher, 4-view equal-weighted soft targets on official training images."""
import argparse
import functools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-zip", required=True, type=Path)
    ap.add_argument("--reports-dir", required=True, type=Path,
                    help="Directory containing index-train.csv.gz and split.json")
    ap.add_argument("--teacher-dir", required=True, type=Path, help="Directory with teacher checkpoints")
    ap.add_argument("--clip-weights", type=Path, default=ROOT / "artifacts/weights/ViT-B-32.pt")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/gen2_soft.pt")
    ap.add_argument("--teachers", default="sf-sam,gs-seed2026,gs-ep12,gs-cropmin60,enskd-s42-a050")
    ap.add_argument("--num-classes", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--smoke", action="store_true", help="48-image sanity check")
    args = ap.parse_args()

    os.environ["REP_TRAIN_ZIP"] = str(args.train_zip.resolve())
    os.environ["REP_REPORTS"] = str(args.reports_dir.resolve())

    import torch
    from torch.utils.data import DataLoader
    from aic_clip import predict
    from aic_clip.cache_identity import file_digest
    from aic_clip.data import TrainSet, make_rows

    predict.N_CLASSES = args.num_classes
    predict.AdaptedCLIP = functools.partial(predict.AdaptedCLIP, weights=str(args.clip_weights.resolve()))

    rows = make_rows("train")
    if args.smoke:
        rows = [rows[i * len(rows) // 48] for i in range(48)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    nets, sources = {}, {}
    for name in args.teachers.split(","):
        if not name or name != Path(name).name:
            raise ValueError(f"Invalid teacher name: {name}")
        path = args.teacher_dir / f"{name}.pt"
        net, payload, branch = predict.load_net(path, device, use_ema=True, alpha=0.9, lora_alpha_mode="legacy")
        if payload.get("smoke_only", False) and not args.smoke:
            raise ValueError("Smoke teachers cannot generate full training targets")
        nets[name] = net
        sources[name] = {"sha256": file_digest(path), "branch": branch}
        del payload

    sums = {name: torch.zeros(len(rows), args.num_classes) for name in nets}
    views = ["center448", "center448f", "center512", "center512f"]
    for spec in views:
        view, tf, _, flip = predict.views_from_spec(spec, 448)[0]
        seen = 0
        dl = DataLoader(TrainSet(rows, tf, False), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
        for x, _ in dl:
            if flip:
                x = torch.flip(x, dims=[3])
            x = x.to(device, non_blocking=True)
            with torch.no_grad(), predict.amp_ctx(device):
                for name, net in nets.items():
                    sums[name][seen:seen + len(x)] += net.head(net.forward_features(x)).float().softmax(1).cpu()
            seen += len(x)
        assert seen == len(rows)
        print("TEACHER_VIEW_DONE", view, flush=True)

    probability = sum(s / len(views) for s in sums.values()) / len(sums)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "names": [r["name"] for r in rows],
        "probs": probability.half(),
        "labels": torch.tensor([int(r["cls"]) for r in rows]),
        "alpha": torch.full((len(rows),), 0.5),
        "smoke_only": args.smoke,
        "meta": {
            "teachers": sources,
            "views": views,
            "lora_alpha": 0.9,
            "lora_alpha_mode": "legacy",
            "equal_probability_average": True,
        },
    }, args.output)
    print("TARGETS_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
