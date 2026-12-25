"""Mean anisotropic total variation of relative inverse depth, with a batch sum."""
import torch


def depth_tv(rho):
    """Sum |dx| and |dy| on all in-bounds edges of the finest Bx1xHxW map."""
    if rho.ndim != 4 or rho.shape[1] != 1:
        raise ValueError("Expected a Bx1xHxW relative inverse depth map")
    return (torch.diff(rho, dim=-1).abs().sum() +
            torch.diff(rho, dim=-2).abs().sum()) / (rho.shape[-1] * rho.shape[-2])


def window_tv(terms):
    """Average across input windows associated with one EventWarping update."""
    return torch.stack(terms).mean()
