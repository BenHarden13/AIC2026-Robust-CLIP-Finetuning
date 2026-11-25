"""Train the SafeAug + Early-Crop + 5-Teacher Soft-Target Student (CLIP ViT-B/32)."""
import argparse
import functools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def dict_to_argv(values):
    argv = []
    for k, v in values.items():
        if v is None or v is False:
            continue
        argv.append("--" + k.replace("_", "-"))
        if v is not True:
            argv.append(str(v))
    return argv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-zip", required=True, type=Path, help="Official train.zip archive")
    ap.add_argument("--reports-dir", required=True, type=Path,
                    help="Directory containing index-train.csv.gz and split.json")
    ap.add_argument("--targets", type=Path, default=ROOT / "training_assets/gen2_soft.pt",
                    help="Offline 5-teacher soft targets (.pt)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/semifinal_safeaug_ep20.json")
    ap.add_argument("--clip-weights", type=Path, default=ROOT / "artifacts/weights/ViT-B-32.pt")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/train")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--smoke", action="store_true", help="3-step wiring smoke check")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved config without training")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg.update(
        tag="safeaug_ep20_reproduce",
        soft_target_file=str(args.targets.resolve()),
        workers=args.workers,
        device=args.device,
    )
    if args.smoke:
        cfg.update(
            tag="safeaug_smoke",
            epochs=1,
            swa_epochs=0,
            swa_every=0,
            head_init="random",
            score79_max_steps=3,
            multi_scale="512",
            log_every=1,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        REP_REPORTS=str(args.reports_dir.resolve()),
        REP_RUNS=str((args.output / "runs").resolve()),
        REP_TRAIN_ZIP=str(args.train_zip.resolve()),
        REP_TEST_ZIP=str(ROOT / "NO_TEST_DURING_TRAINING.zip"),
    )
    (args.output / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("RESOLVED_CONFIG", json.dumps(cfg), flush=True)
    if args.dry_run:
        return

    if not args.train_zip.is_file():
        raise FileNotFoundError(args.train_zip)

    from aic_clip import train as trainer

    trainer.AdaptedCLIP = functools.partial(trainer.AdaptedCLIP, weights=str(args.clip_weights.resolve()))
    sys.argv = [sys.argv[0], *dict_to_argv(cfg)]
    trainer.main()
    print("TRAIN_COMPLETE", str(args.output / "runs"), flush=True)


if __name__ == "__main__":
    main()
