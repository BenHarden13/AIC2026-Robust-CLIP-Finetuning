"""Finish the crop ramp while learning rate remains useful, then hold it."""
import math

def crop_min_for_epoch(base, final, epoch, epochs, start_fraction=.35, end_fraction=.65):
    if not 0 < base <= 1 or not 0 <= start_fraction < end_fraction <= 1:
        raise ValueError('Invalid crop schedule')
    if epochs < 1 or not 1 <= epoch <= epochs:
        raise ValueError('Epoch outside schedule')
    if final is None:
        return base
    if not base <= final <= 1:
        raise ValueError('Final area must be no smaller than baseline')
    start = max(1, math.floor(epochs * start_fraction) + 1)
    end = min(epochs, max(start, math.floor(epochs * end_fraction) + 1))
    if start == end:
        return final if epoch >= end else base
    progress = max(0., min(1., (epoch-start)/(end-start)))
    return base + (final-base)*progress
