"""阶段0之一步：只读官方 zip，建立全量逐图索引。

产出（$REP_REPORTS 下）：
  index-train.csv.gz   每张训练图：pos / name / path / cls / bytes / crc32 / w / h / bpp / group / flags
  index-test.csv.gz    测试图索引（无标签）
  index-stats.json     分布统计 + 规则版垃圾标记计数

说明
----
- 只读 zip 中央目录 + 每张图头部 16KB（仅取 JPEG 尺寸），不做任何解码，很快。
- `group` 是"字节级完全相同的图"的并查集组号：同一重复组绝不跨 train/val（见 make_split.py），
  避免复制样本泄漏。
- `flags` 是**规则版**垃圾候选（近纯色 / 过度小 / 极端长宽比 / 字节过小），阈值来自分布统计，
  不含任何人工逐张决策，任何人重跑得到同一结果。
"""
import csv
import gzip
import json
import os
import struct
import zipfile
from collections import Counter, defaultdict

HEAD_BYTES = 16384

ROOT = os.environ.get("REP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get("REP_REPORTS", os.path.join(ROOT, "reports", "repechage"))
TRAIN_ZIP = os.environ.get("REP_TRAIN_ZIP", os.path.join(ROOT, "复赛数据集", "train.zip"))
TEST_ZIP = os.environ.get("REP_TEST_ZIP", os.path.join(ROOT, "复赛数据集", "test.zip"))


def jpeg_dims(prefix):
    """(width, height) of a JPEG from its prefix, or (None, None)."""
    i, n = 2, len(prefix)
    while i + 9 < n:
        if prefix[i] != 0xFF:
            i += 1
            continue
        m = prefix[i + 1]
        if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        seglen = struct.unpack(">H", prefix[i + 2:i + 4])[0]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", prefix[i + 5:i + 9])
            return w, h
        i += 2 + seglen
    return None, None


class Union:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build(path, csv_name, is_train):
    uf = Union()
    rows = []
    bad_header = 0
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        for pos, info in enumerate(infos):
            with zf.open(info) as f:
                w, h = jpeg_dims(f.read(HEAD_BYTES))
            if not w:
                bad_header += 1
            # 训练 zip 的布局是 train/<四位类号>/<文件名>.jpg；测试 zip 扁平、无标签
            cls = info.filename.split("/")[1] if is_train else ""
            bpp = (info.file_size * 8 / (w * h)) if w and h else 0.0
            uf.union((info.CRC, info.file_size), info.filename)
            rows.append({
                "pos": pos,
                "name": os.path.basename(info.filename),
                "path": info.filename,
                "cls": cls,
                "bytes": info.file_size,
                "crc32": info.CRC,
                "w": w, "h": h,
                "bpp": round(bpp, 4),
            })
    # 每个字节级相同组件分配一个连续 group 号（按首次出现顺序，确定性）
    groups = defaultdict(list)
    for r in rows:
        groups[uf.find(r["name"])].append(r)
    gid = 0
    group_of = {}
    dup_groups, dup_extra, cross_groups = 0, 0, 0
    for root, members in groups.items():
        if len(members) > 1:
            dup_groups += 1
            dup_extra += len(members) - 1
            if len({m["cls"] for m in members}) > 1:
                cross_groups += 1
        for m in members:
            group_of[m["name"]] = gid
        gid += 1

    for r in rows:
        r["group"] = group_of[r["name"]]
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, csv_name), "wt", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)

    stats = {
        "zip": os.path.basename(path), "n": len(rows), "bad_header": bad_header,
        "dup_groups": dup_groups, "dup_extra_files": dup_extra,
        "dup_cross_class_groups": cross_groups,
        "n_groups": gid,
    }
    return rows, stats


def dist(vals, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        out[f"<{hi}"] = sum(1 for v in vals if lo <= v < hi)
    out[f">={edges[-1]}"] = sum(1 for v in vals if v >= edges[-1])
    return out


def main():
    print("train.zip:", TRAIN_ZIP, flush=True)
    print("test.zip :", TEST_ZIP, flush=True)
    train_rows, train_stats = build(TRAIN_ZIP, "index-train.csv.gz", True)
    test_rows, test_stats = build(TEST_ZIP, "index-test.csv.gz", False)

    ws = [r["w"] for r in train_rows if r["w"]]
    hs = [r["h"] for r in train_rows if r["h"]]
    maxdims = [max(r["w"], r["h"]) for r in train_rows if r["w"]]
    bps = [r["bpp"] for r in train_rows if r["bpp"] > 0]

    # 规则版垃圾候选（阈值来自分布，不是拍脑袋）
    flags = Counter()
    for r in train_rows:
        f = []
        if r["bytes"] < 2048:
            f.append("bytes_lt2k")
        if r["bytes"] < 5120 and r["bpp"] > 0 and r["bpp"] < 0.5:
            f.append("bytes_lt5k_lowbpp")
        if r["bpp"] > 0 and r["bpp"] < 0.12:
            f.append("near_solid")
        if r["w"] and max(r["w"], r["h"]) < 128:
            f.append("maxdim_lt128")
        if r["w"] and max(r["w"], r["h"]) > 20000:
            f.append("maxdim_gt20k")
        if r["w"] and (r["w"] / r["h"] > 5 or r["w"] / r["h"] < 0.2):
            f.append("aspect_extreme")
        r["flags"] = "|".join(f)
        for x in f:
            flags[x] += 1
        if f:
            flags["any"] += 1

    train_stats.update({
        "maxdim_hist": dist(maxdims, [100, 200, 300, 400, 500, 600, 800, 1000, 1600, 3000, 10000, 20000]),
        "bytes_hist": dist([r["bytes"] for r in train_rows], [1024, 2048, 5120, 10240, 20480, 51200, 102400, 307200, 1048576, 5242880]),
        "bpp_hist": dist(bps, [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0]),
        "flag_counts": dict(flags),
        "wmin": min(ws), "wmax": max(ws), "hmin": min(hs), "hmax": max(hs),
    })
    test_stats.update({
        "maxdim_hist": dist([max(r["w"], r["h"]) for r in test_rows if r["w"]],
                            [100, 200, 300, 400, 500, 600, 800, 1000, 1600, 3000]),
    })

    with open(os.path.join(OUT, "index-stats.json"), "w", encoding="utf-8") as f:
        json.dump({"train": train_stats, "test": test_stats}, f, ensure_ascii=False, indent=2)

    # 带 flags 重写 train 索引（make_split 的垃圾清单要读 flags 列）
    with gzip.open(os.path.join(OUT, "index-train.csv.gz"), "wt", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(train_rows[0]))
        wtr.writeheader()
        wtr.writerows(train_rows)

    print(json.dumps({"train": {k: v for k, v in train_stats.items() if k != "maxdim_hist"},
                      "test": {k: v for k, v in test_stats.items() if k != "maxdim_hist"}},
                     ensure_ascii=False, indent=1))
    print("INDEX_DONE ->", OUT)


if __name__ == "__main__":
    main()
