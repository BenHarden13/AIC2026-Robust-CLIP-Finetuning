"""阶段0之零步（可选）：获取官方 OpenAI CLIP ViT-B/32 视觉权重并校验 SHA256。

赛题规定骨干必须是官方 CLIP ViT-B/32。本脚本从官方公开地址下载 **原始 ViT-B-32.pt**，
按 SHA256 校验（与 lab/clip_vit.py 的 OFFICIAL_SHA256 一致），并顺带抽出普通 state_dict
（`vit-b32-visual.pt`，键名归一化），供 lab/clip_vit.load_official_visual() 直接加载——
避免每次 torch.load 那个 TorchScript 归档（慢、且小内存机器可能 MemoryError）。

用法
----
    python tools/fetch_weights.py [weights_dir]
    # 默认 weights_dir = $REP_ROOT/artifacts/weights

若已有校验通过的 ViT-B-32.pt，可只跑抽离：
    python tools/fetch_weights.py --extract-only
"""
import argparse
import hashlib
import os
import sys
import urllib.request

SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
URL = ("https://openaipublic.azureedge.net/clip/models/%s/ViT-B-32.pt" % SHA256)
ROOT = os.environ.get("REP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst):
    """带断点续传的下载（官方 CDN 支持 Range）。"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
    with urllib.request.urlopen(req) as r, open(dst, "ab") as f:
        total = r.headers.get("Content-Length")
        total = (int(total) + have) if total else None
        got = have
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if total:
                print("\r  %.1f/%.1f MB" % (got / 1e6, total / 1e6), end="", flush=True)
    print()


def extract(ts_path, out_path):
    """抽出 visual.* 权重，键名 transformer.resblocks.N -> transformer.N（TorchScript 归档特性）。"""
    import torch
    from collections import OrderedDict
    state = torch.load(ts_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        state = state.state_dict()
    elif "state_dict" in state:
        state = state["state_dict"]
    visual = OrderedDict()
    for k, v in state.items():
        if k.startswith("visual."):
            visual[k[len("visual."):].replace("transformer.resblocks.", "transformer.")] = v
    torch.save(visual, out_path)
    print("extracted ->", out_path, "keys:", len(visual))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights_dir", nargs="?", default=os.path.join(ROOT, "artifacts", "weights"))
    ap.add_argument("--extract-only", action="store_true")
    a = ap.parse_args()
    ts = os.path.join(a.weights_dir, "ViT-B-32.pt")
    ex = os.path.join(a.weights_dir, "vit-b32-visual.pt")

    if not a.extract_only:
        if os.path.exists(ts) and sha256_file(ts) == SHA256:
            print("已存在且 SHA256 校验通过:", ts)
        else:
            print("下载官方 ViT-B-32.pt ->", ts)
            download(URL, ts)
            got = sha256_file(ts)
            if got != SHA256:
                raise SystemExit("SHA256 不符：期望 %s，实际 %s" % (SHA256, got))
            print("SHA256 校验通过")

    if not os.path.exists(ex) or os.path.getmtime(ex) < os.path.getmtime(ts):
        extract(ts, ex)
    else:
        print("已存在抽取文件:", ex)
    print("WEIGHTS_READY")


if __name__ == "__main__":
    main()
