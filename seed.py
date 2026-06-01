import random

import numpy as np

def set_seed(seed: int = 42) -> None:
    """난수 시드를 고정하여 실험 재현성을 유지합니다."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
