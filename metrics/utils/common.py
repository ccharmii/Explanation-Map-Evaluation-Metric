## metrics/utils/common.py


import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage.filters import gaussian_filter

def auc(arr: np.ndarray) -> float:
    """Compute normalized Area Under Curve (AUC)."""
    return (arr.sum() - arr[0] / 2 - arr[-1] / 2) / (arr.shape[0] - 1)

def gaussian_blur_kernel(klen: int, nsig: int) -> torch.Tensor:
    """Return a Gaussian blur kernel."""
    inp = np.zeros((klen, klen))
    inp[klen // 2, klen // 2] = 1
    k = gaussian_filter(inp, nsig)
    kern = np.zeros((3, 3, klen, klen))
    for i in range(3):
        kern[i, i] = k
    return torch.from_numpy(kern.astype("float32"))

def blur_fn(x: torch.Tensor, klen: int = 11, nsig: int = 5) -> torch.Tensor:
    """Apply Gaussian blur with given kernel size and sigma."""
    kernel = gaussian_blur_kernel(klen, nsig).to(x.device)
    return F.conv2d(x, kernel, padding=klen // 2)
