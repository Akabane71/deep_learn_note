# 取部分的数据为训练数据

import json
from pathlib import Path
import random
BASE_DIR = Path(__file__).resolve().parent.parent

data_path = BASE_DIR / 'data' / "nekoqa.json"
save_path = BASE_DIR / 'data' / "nekoqa_train_samples.json"


with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)
    
# 随机取前1000条作为训练数据
train_samples = random.sample(data, 1000)
with open(save_path, "w", encoding="utf-8") as f:
    json.dump(train_samples, f, ensure_ascii=False, indent=2)

print(f"Saved {len(train_samples)} training samples to {save_path}")