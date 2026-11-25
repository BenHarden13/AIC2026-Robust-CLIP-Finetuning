"""阶段0之二步：按重复组分层的训练/验证划分 + 规则版垃圾清单。

前置：先跑 tools/build_index.py 产出 $REP_REPORTS/index-train.csv.gz。

规则
----
- 同一"重复组"（字节级完全相同的图）绝不跨 train/val，避免复制样本泄漏到验证集。
- 分层：每个类内部按组划分（seed=42 固定），保证 val 覆盖全部类别。
- 同时输出"干净 val"（剔除规则版垃圾），降低评估噪声；train.py 的 --val 默认就是 val_clean。

产出（$REP_REPORTS 下）：
  split.json        train_names / val_names / val_clean_names + 统计
  junk-rules.json   规则版垃圾名单（near_solid / bytes_lt2k / ...）与计数
"""
import csv
import gzip
import json
import os
import random
from collections import Counter, defaultdict

ROOT = os.environ.get("REP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get("REP_REPORTS", os.path.join(ROOT, "reports", "repechage"))
VAL_FRAC = float(os.environ.get("VAL_FRAC", "0.12"))
SEED = int(os.environ.get("SPLIT_SEED", "42"))


def main():
    idx_path = os.path.join(OUT, "index-train.csv.gz")
    if not os.path.exists(idx_path):
        raise SystemExit("缺少 %s，请先运行 tools/build_index.py" % idx_path)
    rows = []
    with gzip.open(idx_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["bytes"] = int(r["bytes"])
            rows.append(r)

    byclass = defaultdict(list)
    for r in rows:
        byclass[r["cls"]].append(r)

    rng = random.Random(SEED)
    train, val = [], []
    for cls in sorted(byclass):
        items = sorted(byclass[cls], key=lambda r: r["group"])
        groups = defaultdict(list)
        for r in items:
            groups[r["group"]].append(r)
        gids = sorted(groups)
        rng.shuffle(gids)
        target = len(items) * VAL_FRAC
        v = []
        for g in gids:
            if len(v) >= target:
                break
            v.extend(groups[g])
        picked = {r["name"] for r in v}
        val.extend(v)
        train.extend([r for r in items if r["name"] not in picked])

    junk = [r for r in rows if r["flags"]]
    junk_rules = {
        "n_junk_rule": len(junk),
        "frac": round(len(junk) / len(rows), 4),
        "by_flag": dict(Counter(f for r in junk for f in r["flags"].split("|"))),
        "junk_names": [r["name"] for r in junk],
    }
    val_clean = [r["name"] for r in val if not r["flags"]]

    split = {
        "seed": SEED, "val_frac_target": VAL_FRAC,
        "n_train": len(train), "n_val": len(val),
        "classes_train": len({r["cls"] for r in train}),
        "classes_val": len({r["cls"] for r in val}),
        "n_val_clean": len(val_clean),
        "val_class_min": min(Counter(r["cls"] for r in val).values()),
        "val_class_max": max(Counter(r["cls"] for r in val).values()),
        "train_names": sorted(r["name"] for r in train),
        "val_names": sorted(r["name"] for r in val),
        "val_clean_names": sorted(val_clean),
    }
    with open(os.path.join(OUT, "split.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False)
    with open(os.path.join(OUT, "junk-rules.json"), "w", encoding="utf-8") as f:
        json.dump(junk_rules, f, ensure_ascii=False, indent=1)

    print("train", len(train), "val", len(val), "val_clean", len(val_clean))
    print("val classes", split["classes_val"], "min/max per class",
          split["val_class_min"], split["val_class_max"])
    print("junk", len(junk), junk_rules["by_flag"])
    print("SPLIT_DONE ->", OUT)


if __name__ == "__main__":
    main()
