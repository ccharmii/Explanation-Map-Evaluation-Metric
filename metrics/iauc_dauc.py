# metrics/iauc_dauc.py
import numpy as np
import torch
import torch.nn as nn
from metrics.utils.common import auc, blur_fn
from metrics.utils.rise_utils import CausalMetric

def calc_iauc_and_dauc(
    model: nn.Module,
    img_dataloader,
    exp_dataloader,
    img_size: int = 224,
    device: str = "cuda",
    step: int = 224,    # number of pixels modified per iteration
    seed: int = 42
):
    """
    Calculate IAUC and DAUC scores for a dataset.

    Args:
        model: PyTorch model with forward(x, softmax=True) -> predictions
        img_dataloader: dataloader yielding dicts with 'image'
        exp_dataloader: dataloader yielding explanation maps
        img_size: input image size
        device: device to run computations on
        step: number of pixels modified per iteration
        seed: randomness control for RISE-like metrics
    """
    # 재현성
    try:
        from metrics.utils.seed_utils import set_seed
        set_seed(seed)
    except Exception:
        pass

    model.eval()
    insertion = CausalMetric(model, mode="ins", step=step, substrate_fn=lambda x: blur_fn(x))
    deletion  = CausalMetric(model, mode="del", step=step, substrate_fn=torch.zeros_like)

    ins_scores, del_scores = [], []
    exp_iter = iter(exp_dataloader)

    with torch.no_grad():
        for data in img_dataloader:
            imgs = data["image"].to(device)
            exps = next(exp_iter)

            ins_result = insertion.evaluate(imgs, exps, batch_size=len(imgs))
            ins_scores.append(auc(ins_result.mean(1)))

            del_result = deletion.evaluate(imgs, exps, batch_size=len(imgs))
            del_scores.append(auc(del_result.mean(1)))

    return float(np.mean(ins_scores)), float(np.mean(del_scores))
