"""复赛本地实验的数据层：读对齐缓存（最长边 500）、按重复组固定划分、可配增强。"""
import csv
import gzip
import json
import os
import random
import zipfile
from io import BytesIO

import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .clip_vit import MEAN, STD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 目录可被环境变量覆盖，便于同一份代码在本机与集群上运行（集群无中文目录、缓存在别处）
REP = os.environ.get("REP_REPORTS", os.path.join(ROOT, "reports", "repechage"))
CACHE = os.environ.get("REP_CACHE", os.path.join(ROOT, "data", "repechage", "train500"))
ZIP = os.environ.get("REP_TRAIN_ZIP", os.path.join(ROOT, "复赛数据集", "train.zip"))
TRAIN_DIR = os.environ.get("REP_TRAIN_DIR", "")
TEST_ZIP = os.environ.get("REP_TEST_ZIP", os.path.join(ROOT, "复赛数据集", "test.zip"))
NORM = T.Normalize(MEAN, STD)


def load_index():
    with gzip.open(os.path.join(REP, "index-train.csv.gz"), "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_split():
    with open(os.path.join(REP, "split.json"), encoding="utf-8") as f:
        return json.load(f)


def load_junk():
    with open(os.path.join(REP, "junk-rules.json"), encoding="utf-8") as f:
        return set(json.load(f)["junk_names"])


def make_rows(which="train", drop_rule_junk=False, extra_exclude=()):
    """which: split.json 里的 <which>_names 键，如 train | val | val_clean | val_testlike | all。"""
    idx = load_index()
    sp = load_split()
    junk = load_junk() if drop_rule_junk else set()
    exclude = junk | set(extra_exclude)
    if which == "all":
        keep = {r["name"] for r in idx} - exclude
    else:
        key = f"{which}_names"
        if key not in sp:
            raise ValueError(f"split.json 里没有 {key}")
        keep = set(sp[key]) - exclude
    return [r for r in idx if r["name"] in keep]


class JpegAug:
    """随机 JPEG 重编码：把「训练图是异质网络图、测试图是统一 JPEG」这个域差抹平。

    实测（2026-09-28，各抽 120 张）：
      测试集 最长边 400~500（中位 500），量化表**全部**是 (8,6)（≈ quality 75）—— 统一编码管线；
      训练集 最长边 70~5796，量化表混杂 (6,4)/(8,6)/(1,1) —— 网络抓取的原始异质图。
    这个差异是我们本地 val 到官方分之间 7 分差距最可能的来源之一，属于纯训练增强、无先验依赖。
    """

    def __init__(self, qmin=50, qmax=90, p=0.5):
        self.qmin, self.qmax, self.p = qmin, qmax, p

    def __call__(self, im):
        if random.random() > self.p:
            return im
        buf = BytesIO()
        im.convert("RGB").save(buf, format="JPEG",
                               quality=random.randint(self.qmin, self.qmax))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def train_transform(res=224, crop_min=0.7, hflip=True, color_jitter=0.0,
                    randaugment=0, erase=0.0, ratio=(0.85, 1.15), jpeg_aug=0,
                    randaug_mag=7, blur=0.0, pre_resize=0):
    ops = []
    if pre_resize:
        # 预缩放：对齐官方测试集的输入密度（实测测试集短边中位 375px，训练集 480px）
        ops.append(T.Resize(int(pre_resize), interpolation=InterpolationMode.BICUBIC))
    if jpeg_aug:
        ops.append(JpegAug(50, 90, jpeg_aug))
    ops.append(T.RandomResizedCrop(res, scale=(crop_min, 1.0), ratio=ratio,
                                   interpolation=InterpolationMode.BICUBIC))
    if hflip:
        ops.append(T.RandomHorizontalFlip())
    if color_jitter:
        ops.append(T.ColorJitter(color_jitter, color_jitter, color_jitter, 0.02))
    if randaugment:
        # magnitude 可调：torchvision 默认 9，CLIP 微调配方常用 m=9 / mstd=0.5；
        # 我们此前写死 7。RandAugment 是实测迁移率最高（375%）的杠杆，值得调这个旋钮。
        ops.append(T.RandAugment(num_ops=randaugment, magnitude=randaug_mag,
                                 interpolation=InterpolationMode.BICUBIC,
                                 fill=[round(255 * v) for v in MEAN]))
    if blur:
        # 域匹配：我们实测官方测试集的清晰度(sharpness)比训练集低约 18%、统一 q75 JPEG。
        # 训练时加轻微模糊去匹配这个偏移 —— 与 RandAugment 同属「域鲁棒性」，
        # 是实测迁移率最高(375%)的一类改动。
        ops.append(T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=blur))
    ops += [T.ToTensor(), NORM]
    if erase:
        ops.append(T.RandomErasing(p=erase, scale=(0.02, 0.2)))
    return T.Compose(ops)


def eval_transform(res=224, resize_short=None, center=True):
    short = resize_short or int(round(res * 1.14))
    ops = [T.Resize(short, interpolation=InterpolationMode.BICUBIC)]
    if center:
        ops.append(T.CenterCrop(res))
    ops += [T.ToTensor(), NORM]
    return T.Compose(ops)


class TrainSet(Dataset):
    def __init__(self, rows, transform, use_cache=True):
        self.rows, self.transform, self.use_cache = rows, transform, use_cache
        self._zf = None

    def __len__(self):
        return len(self.rows)

    def _read(self, r):
        if TRAIN_DIR:
            fp = os.path.join(TRAIN_DIR, r["path"])
            if os.path.exists(fp):
                im = Image.open(fp)
                im.load()
                return im
        if self.use_cache:
            p = os.path.join(CACHE, r["cls"], r["name"])
            if os.path.exists(p):
                im = Image.open(p)
                im.load()
                return im
        if self._zf is None:
            self._zf = zipfile.ZipFile(ZIP)
        im = Image.open(BytesIO(self._zf.read(r["path"])))
        im.load()
        return im

    def __getitem__(self, i):
        r = self.rows[i]
        im = self._read(r).convert("RGB")
        return self.transform(im), int(r["cls"])


class TestSet(Dataset):
    """测试集：读官方 test.zip，保持官方条目顺序。

    zip 句柄必须在**每个 worker 进程内**惰性打开：Linux 上 DataLoader 用 fork，
    若在 __init__ 里就打开，所有子进程会共享同一个文件偏移，并发读会互相踩坏
    （症状是 zipfile.BadZipFile: Bad magic number for file header）。
    """

    def __init__(self, names, transform):
        self.names, self.transform = names, transform
        self._zf = None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self._zf is None:
            self._zf = zipfile.ZipFile(TEST_ZIP)
        im = Image.open(BytesIO(self._zf.read(self.names[i])))
        im.load()
        return self.transform(im.convert("RGB")), i


def test_names():
    with zipfile.ZipFile(TEST_ZIP) as zf:
        return [i.filename for i in zf.infolist() if not i.is_dir()]


def n_classes_default():
    """从索引推导类别数（各阶段类别数不同：初赛/半决赛 500、复赛 750）。"""
    return max(int(r["cls"]) for r in load_index()) + 1


def class_counts(rows, n_classes=None):
    n_classes = n_classes or n_classes_default()
    c = torch.zeros(n_classes)
    for r in rows:
        c[int(r["cls"])] += 1
    return c


def group_split_consistent():
    """自检：同一重复组不跨 train/val。"""
    sp = load_split()
    idx = {r["name"]: r["group"] for r in load_index()}
    g = {}
    bad = 0
    for name in sp["train_names"]:
        g.setdefault(idx[name], set()).add("train")
    for name in sp["val_names"]:
        g.setdefault(idx[name], set()).add("val")
    for v in g.values():
        if len(v) > 1:
            bad += 1
    return bad
