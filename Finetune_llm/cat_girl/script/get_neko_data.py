# 从hugging face下载neko数据集并保存为json格式
# 格式为 [{"instruction": "...", "output": "..." }, ...]

from datasets import load_dataset
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# 加载 Hugging Face 数据集
# 若数据集需要权限，请提前执行：huggingface-cli login
print("Loading dataset...")
dataset = load_dataset("liumindmind/NekoQA-10K")

# 通常数据集只有 train split
dataset = dataset["train"]

output_data = []

print("Processing items...")
for item in dataset:
    # 防止缺字段造成报错
    instruction = item.get("instruction", "")
    output = item.get("output", "")
    
    output_data.append({
        "instruction": instruction,
        "output": output
    })

# 保存 JSON
save_path = BASE_DIR / 'data' / "nekoqa.json"
with open(save_path, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

print(f"Done! 已保存为: {save_path.resolve()}")
print(f"共 {len(output_data)} 条数据。")
