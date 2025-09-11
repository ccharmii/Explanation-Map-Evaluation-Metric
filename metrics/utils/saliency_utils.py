## metrics/utils/saliency_utils.py

import os
import numpy as np
import torch
from torch.autograd import Variable
from PIL import Image

FORWARD_BZ = 5000


def forward_batch(model, inputs, batchsize):
    """Run model forward in batches and return logits (numpy)."""
    out_list = []
    for i in range(0, inputs.shape[0], batchsize):
        batch = inputs[i:i + batchsize]
        output = model(batch.cuda(), softmax=False)
        logits = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(logits):
            logits = torch.as_tensor(logits)
        if logits.dim() == 1:  # ensure shape (B, C)
            logits = logits.unsqueeze(0)
        out_list.append(logits.detach().cpu().numpy())
    return np.concatenate(out_list, axis=0)


def get_exp_infid(img, model, fname, exp_path, label, pdt, pert="Gaussian"):
    """Compute Infidelity score for one image/explanation pair."""
    base_id = os.path.basename(fname)
    exp = np.array(
        Image.open(os.path.join(exp_path, base_id)).resize((224, 224), resample=Image.BILINEAR),
        dtype=np.uint8
    )
    exp_copy = exp.flatten()
    norm = np.linalg.norm(exp_copy)

    noise = np.random.normal(size=(50, exp_copy.shape[0])) * 0.2
    indices = np.random.choice(exp_copy.shape[0], size=(50, exp_copy.shape[0]))
    exp_sum = np.sum(noise * exp_copy[indices], axis=1)

    imgs = np.tile(img.cpu().numpy(), (50, 1, 1, 1))
    imgs = imgs.reshape((50, 3, 224, 224)).astype(np.float32)
    imgs = Variable(torch.from_numpy(imgs).cuda(), requires_grad=False)

    cls = int(label.item()) if torch.is_tensor(label) else int(label)

    out = forward_batch(model, imgs, FORWARD_BZ)
    pdt_rm = out[:, cls]
    pdt_diff = np.squeeze(pdt - pdt_rm)

    beta = np.mean(pdt_diff * exp_sum) / np.mean(exp_sum * exp_sum)
    exp_sum *= beta
    infid = np.mean((pdt_diff - exp_sum) ** 2)

    return infid / (norm + 1e-8)


def get_exp_sens(img, model, fname, exp_path, label, sen_r, sen_N, pert="Gaussian"):
    """Compute Sensitivity score for one image/explanation pair."""
    base_id = os.path.basename(fname)
    expl = np.array(
        Image.open(os.path.join(exp_path, base_id)).resize((224, 224), resample=Image.BILINEAR),
        dtype=np.uint8
    )
    norm = np.linalg.norm(expl)

    max_diff = -np.inf
    for _ in range(sen_N):
        noise = np.random.uniform(-sen_r, sen_r, size=img.cpu().numpy().shape)
        X_noisy = img + torch.from_numpy(noise).float().to(img.device)
        with torch.no_grad():
            _, expl_eps_tensor = model(X_noisy.unsqueeze(0))
        expl_eps = expl_eps_tensor.squeeze().cpu().numpy()
        diff = np.linalg.norm(expl - expl_eps) / (norm + 1e-8)
        max_diff = max(max_diff, diff)

    return max_diff
