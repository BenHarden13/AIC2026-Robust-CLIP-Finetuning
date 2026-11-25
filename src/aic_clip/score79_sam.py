"""Fixed-rho GSAM for the project's single-device mixed fine-tuning recipe."""
import json
import math
import torch


class Score79SAM:
    def __init__(self, base, params, rho=0.05, alpha=0.0, outer_clip=0.0):
        self.base = base
        self.params = list(params)
        self.rho, self.alpha, self.outer_clip = float(rho), float(alpha), float(outer_clip)
        if not self.params or any(not math.isfinite(v) or v < 0 for v in (self.rho, self.alpha, self.outer_clip)):
            raise ValueError('Invalid GSAM parameters')
        self.e = [torch.zeros_like(p) for p in self.params]
        self.old_g = [None] * len(self.params)
        self.active = False
        self.steps = 0
        self.last = {}

    def _norm(self, gradients):
        values = [g.float().norm(2) for g in gradients if g is not None]
        return torch.norm(torch.stack(values), 2) if values else self.params[0].new_zeros((), dtype=torch.float32)

    @torch.no_grad()
    def first_step(self):
        if self.active:
            raise RuntimeError('SAM ascent already active')
        total = self._norm([p.grad for p in self.params])
        if not bool(torch.isfinite(total)):
            self.base.zero_grad(set_to_none=True)
            raise FloatingPointError('Nonfinite first-pass gradient')
        self.first_norm = float(total)
        scale = self.rho / (self.first_norm + 1e-12)
        for i, (p, e) in enumerate(zip(self.params, self.e)):
            g = p.grad
            self.old_g[i] = g.detach().clone() if g is not None and self.alpha > 0 else None
            if g is None:
                e.zero_()
            else:
                e.copy_(g * scale)
                p.add_(e)
        self.active = True
        self.base.zero_grad(set_to_none=True)

    @torch.no_grad()
    def restore(self):
        if self.active:
            for p, e in zip(self.params, self.e):
                p.sub_(e)
            self.active = False
        self.old_g = [None] * len(self.params)

    @torch.no_grad()
    def second_step(self):
        if not self.active:
            raise RuntimeError('Missing SAM ascent')
        try:
            n1 = self._norm([p.grad for p in self.params])
            if not bool(torch.isfinite(n1)):
                raise FloatingPointError('Nonfinite second-pass gradient')
            inner = n1.new_zeros(())
            # Treat None gradients as zeros over the same complete parameter vector.
            if self.alpha > 0:
                for p, g0 in zip(self.params, self.old_g):
                    if g0 is not None and p.grad is not None:
                        inner.add_((g0.float() * p.grad.float()).sum())
                if not bool(torch.isfinite(inner)):
                    raise FloatingPointError('Nonfinite GSAM inner product')
                if float(n1) > 1e-12:
                    coefficient = inner / n1.square()
                    for p, g0 in zip(self.params, self.old_g):
                        if p.grad is None:
                            if g0 is not None:
                                p.grad = g0.mul(-self.alpha)
                        elif g0 is None:
                            p.grad.mul_(1.0 + self.alpha * coefficient)
                        else:
                            p.grad.add_(g0 - coefficient * p.grad, alpha=-self.alpha)
            update_norm = self._norm([p.grad for p in self.params])
            if not bool(torch.isfinite(update_norm)):
                raise FloatingPointError('Nonfinite GSAM update')
            if self.outer_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.params, self.outer_clip, error_if_nonfinite=True)
            self.last = {'g0_norm': self.first_norm, 'g1_norm': float(n1),
                         'update_norm_before_clip': float(update_norm), 'alpha': self.alpha,
                         'rho': self.rho, 'outer_clip': self.outer_clip}
            self.restore()
            self.base.step()
            self.base.zero_grad(set_to_none=True)
            self.steps += 1
            if self.steps <= 3 or self.steps % 500 == 0:
                info = dict(self.last, step=self.steps)
                if self.params[0].is_cuda:
                    info['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
                print('SCORE79_OPT', json.dumps(info), flush=True)
        except Exception:
            self.restore()
            self.base.zero_grad(set_to_none=True)
            raise
