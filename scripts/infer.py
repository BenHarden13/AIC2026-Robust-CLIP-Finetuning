"""Single-model end-to-end inference: 23-view TTA (dedup cached) + saliency zoom + kNN graph propagation + Sinkhorn."""
import argparse
import functools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-zip", required=True, type=Path, help="Official test.zip archive")
    ap.add_argument("--checkpoint", required=True, type=Path, help="Single student checkpoint (.pt)")
    ap.add_argument("--clip-weights", type=Path, default=ROOT / "artifacts/weights/ViT-B-32.pt",
                    help="Official OpenAI CLIP ViT-B/32 weights (SHA256 verified)")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/predict")
    ap.add_argument("--num-classes", type=int, default=500)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--smoke", action="store_true", help="Run 32-image sanity check")
    args = ap.parse_args()

    os.environ["REP_TEST_ZIP"] = str(args.test_zip.resolve())
    os.environ["REP_WEIGHT_KEY"] = "model_swad"

    import torch
    from aic_clip import predict
    from aic_clip.cache_identity import dataset_identity, file_digest
    from aic_clip.postprocess import build_graph, propagate
    from aic_clip.view_cache import ViewCache

    torch.set_num_threads(args.threads)
    predict.N_CLASSES = args.num_classes
    predict.AdaptedCLIP = functools.partial(predict.AdaptedCLIP, weights=str(args.clip_weights.resolve()))

    identity = dataset_identity(args.test_zip)
    names = predict.test_names()
    if args.smoke:
        names = names[::max(1, len(names) // 32)][:32]
        predict.test_names = lambda: list(names)
    if len(names) < 16:
        raise ValueError("At least 16 images are required for k=15 graph propagation.")

    args.output.mkdir(parents=True, exist_ok=True)
    proof_path = ROOT / "configs" / "geometry_proof.json"
    cache = ViewCache(predict, ROOT, args.output / "view_cache", proof_path, args.test_zip)
    cache.install()

    raw_dir = args.output / "raw"
    sys.argv = [
        sys.argv[0],
        "--ckpt", str(args.checkpoint.resolve()),
        "--submit", str(raw_dir),
        "--views", "center448,center448f,fivecrop448,fivecrop448f,fivecrop512,fivecrop512f,center512",
        "--res-base", "448",
        "--alpha", "0.9",
        "--lora-alpha-mode", "legacy",
        "--view-fusion", "confwt",
        "--view-conf-pow", "2",
        "--zoom-view", "0.75",
        "--zoom-weight", "0.3",
        "--sinkhorn-iters", "0",
        "--batch", str(args.batch),
        "--workers", str(args.workers),
        "--device", args.device,
        "--retrieval-betas", "0",
        "--retrieval-lams", "0",
    ]
    predict.main()

    pack = torch.load(raw_dir / "probs.pt", map_location="cpu", weights_only=True)
    indices, weights = build_graph(pack["feat"], k=15, power=20.0, chunk=512)
    probs = propagate(pack["probs_pre"], indices, weights, alpha=0.45, iterations=2, chunk=512)
    probs = predict.sinkhorn_balance(probs, iters=30, strength=1.0)

    info = predict.export_submission(
        pack["names"],
        probs.argmax(1).tolist(),
        str(args.output),
        {
            "checkpoint_sha256": file_digest(args.checkpoint),
            "source_weights": "model_swad",
            "inference_model_count": 1,
            "test_archive_identity": identity,
            "smooth": [15, 20.0, 0.45, 2],
            "sinkhorn_iters": 30,
            "sinkhorn_strength": 1.0,
            "alpha": 0.9,
            "lora_alpha_mode": "legacy",
            "view_fusion": "confwt",
            "view_conf_pow": 2,
            "zoom_view": 0.75,
            "zoom_weight": 0.3,
            "smoke_only": args.smoke,
        },
    )
    (args.output / "reproduction_check.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("SMOKE_ONLY" if args.smoke else "INFERENCE_COMPLETE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
