## metrics/utils/saliency_utils.py

import os
import numpy as np
import torch
from torch.autograd import Variable
from PIL import Image

FORWARD_BZ = 50


def forward_batch(model, inputs, batchsize):
    """Run model forward in batches and return logits (numpy)."""
    device = next(model.parameters()).device
    out_list = []
    with torch.no_grad():  
        for i in range(0, inputs.shape[0], batchsize):
            batch = inputs[i:i + batchsize].to(device)
            output = model(batch, softmax=False)
            logits = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(logits):
                logits = torch.as_tensor(logits)
            if logits.dim() == 1:  # ensure shape (B, C)
                logits = logits.unsqueeze(0)
            out_list.append(logits.detach().cpu().numpy())
    return np.concatenate(out_list, axis=0)


def get_exp_infid(img, model, fname, exp_path, label, pdt, pert="Gaussian",
                  n_pert: int = 50, sigma: float = 0.2):
    """
    Infidelity score for one image/explanation pair.

    정의:
        E_I [ ( f(x) - f(x - I) - beta * <Phi(x), I> )^2 ] / ||Phi(x)||

    여기서 I는 입력에 대한 작은 perturbation.
    """
    base_id = os.path.basename(fname)

    # 1) 설명맵 Phi(x) 로드 (PNG → float)
    expl = np.array(
        Image.open(os.path.join(exp_path, base_id)).resize((224, 224), resample=Image.BILINEAR),
        dtype=np.float32
    )

    # HxW 혹은 HxWx3인 경우 모두 처리
    if expl.ndim == 3:         # (H, W, C)
        expl = expl.mean(axis=2)   # 채널 평균해서 2D로
    expl_flat = expl.flatten()
    norm = np.linalg.norm(expl_flat) + 1e-8

    # 2) perturbation I 샘플링 (입력과 같은 shape)
    img_np = img.cpu().numpy()          # (C, H, W)
    C, H, W = img_np.shape

    if pert == "Gaussian":
        I = np.random.normal(loc=0.0, scale=sigma, size=(n_pert, C, H, W)).astype(np.float32)
    else:
        # 필요하면 다른 타입도 추가
        I = np.random.uniform(-sigma, sigma, size=(n_pert, C, H, W)).astype(np.float32)

    # 3) x - I 만들고 모델 통과 (f(x - I))
    imgs_pert = img_np[None, ...] - I               # (n_pert, C, H, W)
    imgs_pert = torch.from_numpy(imgs_pert).float().cuda()

    out_pert = forward_batch(model, imgs_pert, FORWARD_BZ)  # (n_pert, num_classes)

    cls = int(label) if not torch.is_tensor(label) else int(label.item())
    f_xI = out_pert[:, cls]                          # (n_pert,)

    # 4) f(x) - f(x - I)
    f_x = float(np.squeeze(pdt))                     # 스칼라
    delta_f = f_x - f_xI                             # (n_pert,)

    # 5) <Phi(x), I> 계산 (I를 2D로 평균내서 expl과 맞추기)
    I_2d = I.mean(axis=1)                            # (n_pert, H, W)
    I_flat = I_2d.reshape(n_pert, -1)                # (n_pert, H*W)

    inner = (I_flat * expl_flat[None, :]).sum(axis=1)  # (n_pert,)

    # 6) beta 최적화 & Infidelity 계산
    num = np.mean(inner * delta_f)
    den = np.mean(inner * inner) + 1e-8
    beta = num / den

    proj = beta * inner
    infid = np.mean((proj - delta_f) ** 2) / norm

    return infid


def get_exp_sens(img, model, fname, exp_path, label, sen_r, sen_N, pert="Gaussian"):
    """
    Sensitivity (SENS_MAX) for one image.

    정의:
        max_{||δ|| <= ε} ||Φ(x + δ) - Φ(x)||_2 / ||Φ(x)||_2
    """
    img_np = img.cpu().numpy()

    # 1) baseline explanation Φ(x) 계산
    with torch.no_grad():
        _, expl_orig_tensor = model(img.unsqueeze(0))
    expl_orig = expl_orig_tensor.squeeze().cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(expl_orig) + 1e-8

    max_diff = 0.0
    for _ in range(sen_N):
        # 2) 작은 perturbation δ 샘플링
        if pert == "Gaussian":
            noise = np.random.normal(0.0, sen_r, size=img_np.shape).astype(np.float32)
        else:
            noise = np.random.uniform(-sen_r, sen_r, size=img_np.shape).astype(np.float32)

        X_noisy = img + torch.from_numpy(noise).float().to(img.device)

        # 3) Φ(x + δ) 계산
        with torch.no_grad():
            _, expl_eps_tensor = model(X_noisy.unsqueeze(0))
        expl_eps = expl_eps_tensor.squeeze().cpu().numpy().astype(np.float32)

        # 4) 상대 변화량 계산
        diff = np.linalg.norm(expl_orig - expl_eps) / norm
        if diff > max_diff:
            max_diff = diff

    return max_diff
