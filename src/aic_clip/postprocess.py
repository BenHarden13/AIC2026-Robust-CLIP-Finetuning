"""Bounded-memory propagation and a fixed soft consistency weight for TTA."""
import math

import torch
from torch.nn import functional as F


def consistency_factor(probability, other_mean, strength=.5):
    """Downweight disagreement gently; no image or view is rejected."""
    middle = (probability + other_mean) * .5
    tiny = torch.finfo(probability.dtype).tiny
    left = probability * (probability.clamp_min(tiny).log() - middle.clamp_min(tiny).log())
    right = other_mean * (other_mean.clamp_min(tiny).log() - middle.clamp_min(tiny).log())
    js = .5 * (left.sum(1) + right.sum(1))
    return (1. - strength * js / math.log(2.)).clamp(1.-strength, 1.)


def build_graph(features, k=15, power=20., chunk=512):
    """Exact cosine top-k by row blocks; never allocate an N-by-N tensor."""
    features = F.normalize(features.float(), dim=-1)
    count = len(features)
    if not 0 < k < count or chunk <= 0:
        raise ValueError('Invalid graph dimensions')
    indices, weights = [], []
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        similarity = features[start:end] @ features.T
        rows = torch.arange(end-start)
        similarity[rows, torch.arange(start, end)] = -1
        values, selected = similarity.topk(k, dim=1)
        indices.append(selected)
        weights.append((values * power).softmax(1))
    return torch.cat(indices), torch.cat(weights)


def propagate(probability, indices, weights, alpha=.45, iterations=2, chunk=512):
    """Preserve original index_add order within each row, using bounded blocks."""
    base = probability.float()
    count, classes = base.shape
    if indices.shape != weights.shape or len(indices) != count or iterations < 0:
        raise ValueError('Invalid propagation inputs')
    current = base.clone()
    for _ in range(iterations):
        updated = torch.empty_like(base)
        for start in range(0, count, chunk):
            end = min(start + chunk, count)
            neighbors = indices[start:end].reshape(-1)
            weight = weights[start:end].reshape(-1)
            rows = torch.arange(end-start)[:, None].expand_as(indices[start:end]).reshape(-1)
            mass = torch.zeros((end-start, classes), dtype=base.dtype)
            normalizer = torch.zeros_like(mass)
            mass.index_add_(0, rows, current[neighbors] * weight[:, None])
            normalizer.index_add_(0, rows, weight[:, None].expand(-1, classes))
            updated[start:end] = (1-alpha)*base[start:end] + alpha*mass/normalizer.clamp_min(1e-8)
        current = updated
    return current / current.sum(1, keepdim=True)
