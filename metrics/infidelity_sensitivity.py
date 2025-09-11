## metrics/infidelity_sensitivity.py

import numpy as np
import torch
from metrics.utils.saliency_utils import get_exp_infid, get_exp_sens


def calc_infid_and_sens(
    model,
    dataloader,
    exp_path: str,
    loss_status: int,
    lsc_dict: dict,
    sen_r: float = 0.2,
    sen_N: int = 50,
    pert: str = "Gaussian",
    max_samples: int = 50
):
    """
    Calculate Infidelity and Sensitivity for a dataset.

    Args:
        model: PyTorch model
        dataloader: yields dicts with 'image', 'label', 'names'
        exp_path: path to explanation maps (PNG)
        loss_status: label correction flag (SCOUTER specific)
        lsc_dict: label correction dictionary
        sen_r: perturbation radius
        sen_N: number of perturbation samples
        pert: perturbation type ('Gaussian' supported)
        max_samples: maximum number of images to evaluate
    """
    model.eval()
    infids, sens_vals = [], []

    for i, batch in enumerate(dataloader):
        if i >= max_samples:
            break
        X_all = batch["image"].cuda()
        y_all = batch["label"].cuda()
        names = batch["names"]

        # SCOUTER-specific negative correction
        if loss_status < 0:
            y_all = torch.tensor([lsc_dict[str(y.item())] for y in y_all], device=y_all.device)

        for img, yy, fname in zip(X_all, y_all, names):
            with torch.no_grad():
                x = img.unsqueeze(0)
                output = model(x, softmax=False)
                logits = output[0] if isinstance(output, tuple) else output
                if not torch.is_tensor(logits):
                    logits = torch.as_tensor(logits)
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)

                cls = int(yy.item()) if torch.is_tensor(yy) else int(yy)
                pdt_val = logits[:, cls].detach().cpu().numpy()

            infid = get_exp_infid(img, model, fname, exp_path, yy, pdt_val, pert)
            sens  = get_exp_sens(img, model, fname, exp_path, yy, sen_r, sen_N, pert)

            infids.append(infid)
            sens_vals.append(sens)

    return float(np.mean(infids)), float(np.mean(sens_vals))
