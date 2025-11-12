# utils/seed_utils.py
import os, random
import numpy as np
import torch

def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 일부 연산 결정론 강제 (경고는 허용)
    torch.use_deterministic_algorithms(True, warn_only=True)
