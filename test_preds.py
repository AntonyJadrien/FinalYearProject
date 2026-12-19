import torch
import numpy as np
import pandas as pd
from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel
from src.data.preprocessing import NSLDataPreprocessor
from src.data.sequence_builder import build_sequences_from_arrays
from src.data.config import NSL_KDD_COLUMNS, ATTACK_TO_CLASS, CLASS_NAMES

m = IntrusionModel(ModelConfig(input_dim=122, seq_len=10, num_classes=5))
m.load_state_dict(torch.load('artifacts/global_model.pt', map_location='cpu', weights_only=True))
m.eval()

prep = NSLDataPreprocessor()
train_df = pd.read_csv('data/raw/KDDTrain+.txt', header=None, names=NSL_KDD_COLUMNS)
prep.fit(train_df)

test_df = pd.read_csv('data/raw/KDDTest+.txt', header=None, names=NSL_KDD_COLUMNS)
X_t, y_t = prep.transform(test_df)
X_seq, y_seq = build_sequences_from_arrays(X_t, y_t, seq_len=10, stride=1, label_mode='last')

for c_idx, c_name in CLASS_NAMES.items():
    idxs = np.where(y_seq == c_idx)[0]
    with torch.no_grad():
        preds = torch.argmax(m(torch.tensor(X_seq[idxs], dtype=torch.float32)), dim=1).numpy()
    correct = (preds == c_idx).sum()
    pct = (correct / len(idxs)) * 100
    print(f"Class {c_name} (target={c_idx}): {correct}/{len(idxs)} correct ({pct:.2f}%)")
