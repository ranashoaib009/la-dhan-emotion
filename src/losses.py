import torch


def asymmetric_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_neg: float = 4.0,
    gamma_pos: float = 1.0,
    clip: float = 0.05,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = 1.0 - probs

    if clip > 0:
        xs_neg = (xs_neg + clip).clamp(max=1)

    los_pos = targets * torch.log(xs_pos.clamp_min(1e-8))
    los_pos *= (1.0 - xs_pos).pow(gamma_pos)
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp_min(1e-8))
    los_neg *= xs_pos.pow(gamma_neg)
    return -(los_pos + los_neg).sum(dim=-1).mean()
