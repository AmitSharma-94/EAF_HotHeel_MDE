import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedSILogLoss(nn.Module):
    def __init__(self, variance_focus=0.85, eps=1e-6):
        super().__init__()
        self.variance_focus = variance_focus
        self.eps = eps

    def forward(self, pred, target, mask):
        pred   = pred.reshape(-1)
        target = target.reshape(-1)
        mask   = mask.reshape(-1).bool()

        if mask.sum() < 2:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        pred_m   = pred[mask].clamp(min=self.eps)
        target_m = target[mask].clamp(min=self.eps)

        d = torch.log(pred_m) - torch.log(target_m)

        silog = torch.sqrt(
            (d ** 2).mean() - self.variance_focus * (d.mean() ** 2) + 1e-8
        ) * 10.0

        return silog

class MaskedL1Loss(nn.Module):
    def forward(self, pred, target, mask):
        pred   = pred.reshape(-1)
        target = target.reshape(-1)
        mask   = mask.reshape(-1).bool()

        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        return F.l1_loss(pred[mask], target[mask])
