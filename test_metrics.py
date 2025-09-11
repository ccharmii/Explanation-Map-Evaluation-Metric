import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from PIL import Image
import os

from metrics import calc_iauc_and_dauc, calc_infid_and_sens


# 더미 모델: forward는 (logits, expl_map) 반환
class DummyModel(nn.Module):
    def __init__(self, num_classes=2, img_size=224):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.fc = nn.Linear(3 * img_size * img_size, num_classes)

    def forward(self, x, softmax=False):
        b = x.size(0)
        logits = self.fc(x.view(b, -1))
        if softmax:
            return torch.softmax(logits, dim=1)
        # expl_map은 그냥 랜덤 텐서 반환 (실제 설명맵 대신)
        expl_map = torch.rand(b, self.img_size, self.img_size)
        return logits, expl_map


# 랜덤 데이터셋 + 더미 expl 파일 저장
def make_dummy_dataloader(n=4, img_size=224, exp_dir="dummy_expl"):
    os.makedirs(exp_dir, exist_ok=True)

    images = torch.rand(n, 3, img_size, img_size)
    labels = torch.randint(0, 2, (n,))
    names = []

    for i in range(n):
        fname = f"img_{i}.png"
        names.append(fname)
        # 랜덤 expl 맵 저장
        arr = np.random.randint(0, 256, (img_size, img_size), dtype=np.uint8)
        Image.fromarray(arr).save(os.path.join(exp_dir, fname))

    dataset = [{"image": img, "label": lbl, "names": name}
               for img, lbl, name in zip(images, labels, names)]
    return DataLoader(dataset, batch_size=2), exp_dir


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DummyModel().to(device)

    # IAUC / DAUC 테스트
    img_loader, exp_dir = make_dummy_dataloader()
    exp_loader = DataLoader([np.random.rand(224,224) for _ in range(len(img_loader.dataset))],
                            batch_size=2)

    iauc, dauc = calc_iauc_and_dauc(model, img_loader, exp_loader,
                                    img_size=224, device=device, step=5000)
    print("IAUC:", iauc, "DAUC:", dauc, flush=True)

    # Infidelity / Sensitivity 테스트
    infid, sens = calc_infid_and_sens(
        model, img_loader, exp_path=exp_dir, loss_status=1, lsc_dict={}, max_samples=2)
    print("Infidelity:", infid, "Sensitivity:", sens, flush=True)
