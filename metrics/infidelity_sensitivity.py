# metrics/infidelity_sensitivity.py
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
    max_samples: int = 50,
    device: str = "cuda",
    seed: int = 42,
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
        device: torch device
        seed: for reproducibility
    """
    # 재현성
    try:
        from metrics.utils.seed_utils import set_seed
        set_seed(seed)
    except Exception:
        pass

    model.eval()
    infids, sens_vals = [], []

    for i, batch in enumerate(dataloader):
        if i >= max_samples:
            break

        # CPU/GPU 호환
        X_all = batch["image"].to(device)
        y_all = batch["label"].to(device)
        names = batch["names"]

        # numpy 변환을 쓰는 유틸과 충돌 방지
        X_all.requires_grad_(False)

        # SCOUTER-specific negative correction
        if loss_status < 0:
            y_all = torch.tensor([lsc_dict[str(y.item())] for y in y_all], device=y_all.device)

        for img, yy, fname in zip(X_all, y_all, names):
            with torch.no_grad():
                x = img.unsqueeze(0)
                output = model(x, softmax=False)
                logits = output[0] if isinstance(output, tuple) else output
                if not torch.is_tensor(logits):
                    logits = torch.as_tensor(logits, device=device)
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)

                cls = int(yy.item()) if torch.is_tensor(yy) else int(yy)
                pdt_val = logits[:, cls].detach().cpu().numpy()

            # 항상 detach + 정수 라벨로 전달
            img_det = img.detach()
            yy_det  = cls

            infid = get_exp_infid(img_det, model, fname, exp_path, yy_det, pdt_val, pert)
            sens  = get_exp_sens(img_det, model, fname, exp_path, yy_det, sen_r, sen_N, pert)

            infids.append(infid)
            sens_vals.append(sens)

    return float(np.mean(infids)), float(np.mean(sens_vals))
