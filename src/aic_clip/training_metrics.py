"""Track ordinary top-1 once per optimizer step, before the SAM perturbation."""
import torch

class PlainTrainingAccuracy:
    def __init__(self):
        self.reset_epoch()

    def reset_epoch(self):
        self.last_step = None
        self.correct = 0
        self.count = 0

    @torch.no_grad()
    def observe(self, step, logits, labels):
        if self.last_step == step:
            return
        self.correct += int((logits.detach().float().argmax(1) == labels).sum())
        self.count += len(labels)
        self.last_step = step

    @property
    def value(self):
        return self.correct / max(1, self.count)
