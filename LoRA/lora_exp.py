import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ======================
# 1. 定义 LoRA 线性层
# ======================
class LoRALinear(nn.Linear):
    """
    在普通 Linear 上加一个低秩增量: y = Wx + scaling * BAx
    其中:
    - W: 冻结的原始权重 (来自 nn.Linear)
    - A: (in_features -> r)
    - B: (r -> out_features)
    """
    def __init__(self, in_features, out_features, r=4, alpha=1.0, bias=True):
        super().__init__(in_features, out_features, bias=bias)
        self.r = r
        if r > 0:
            # LoRA 部分：A, B 两个低秩矩阵
            self.lora_A = nn.Linear(in_features, r, bias=False)
            self.lora_B = nn.Linear(r, out_features, bias=False)

            # 按 LoRA 论文：A 正常初始化，B 初始化为 0
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

            # 缩放因子
            self.scaling = alpha / r
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        # 原始线性层输出（W、bias 来自 nn.Linear）
        result = super().forward(x)

        # 如果有 LoRA 分支，就加上增量
        if self.r > 0:
            lora_update = self.lora_B(self.lora_A(x)) * self.scaling
            result = result + lora_update
        return result


# ======================
# 2. 定义一个“传统”网络：简单 MLP
# ======================
class MLPWithLoRA(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=64, num_classes=2, r=4, alpha=8.0):
        super().__init__()
        self.fc1 = LoRALinear(input_dim, hidden_dim, r=r, alpha=alpha)
        self.act = nn.ReLU()
        self.fc2 = LoRALinear(hidden_dim, num_classes, r=r, alpha=alpha)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


# ======================
# 3. 构造一个假数据集（示例用）
# ======================
def get_dummy_dataset(n_samples=1024, input_dim=20, num_classes=2):
    # 随机特征
    X = torch.randn(n_samples, input_dim)
    # 人为构造一个线性可分的标签
    W_true = torch.randn(input_dim, num_classes)
    logits = X @ W_true
    y = torch.argmax(logits, dim=-1)
    return TensorDataset(X, y)


# ======================
# 4. 冻结主干权重，只训练 LoRA 参数
# ======================
def mark_only_lora_as_trainable(model):
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    # 打印一下看有多少可训练参数
    total, trainable = 0, 0
    for p in model.parameters():
        num = p.numel()
        total += num
        if p.requires_grad:
            trainable += num
    print(f"Total params: {total}, Trainable (LoRA) params: {trainable}")


# ======================
# 5. 训练循环：正常 PyTorch 训练，只是参数少了很多
# ======================
def train_lora_mlp():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 超参数
    input_dim = 20
    num_classes = 2
    hidden_dim = 64
    lora_r = 4
    lora_alpha = 8.0
    batch_size = 32
    epochs = 5
    lr = 1e-3

    # 构造模型
    model = MLPWithLoRA(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        r=lora_r,
        alpha=lora_alpha
    ).to(device)

    # 冻结除 LoRA 外的参数
    mark_only_lora_as_trainable(model)

    # 数据
    dataset = get_dummy_dataset(n_samples=2000, input_dim=input_dim, num_classes=num_classes)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 只会更新 requires_grad=True 的参数（即 LoRA A/B）
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += X.size(0)

        print(f"Epoch [{epoch+1}/{epochs}]  "
              f"Loss: {total_loss/total:.4f}  "
              f"Acc: {correct/total:.4f}")


if __name__ == "__main__":
    train_lora_mlp()
