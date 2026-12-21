import copy

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ============================================================
# 1. 공통 설정
# ============================================================
LR = 0.1
EPOCHS = 5
FULL_BATCH = 32

digits = load_digits()
X = digits.images.reshape(len(digits.images), -1) / 16.0
y = digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=1280, stratify=y, random_state=42
)
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


def build_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


torch.manual_seed(42)
init_state = copy.deepcopy(build_model().state_dict())
criterion = nn.CrossEntropyLoss()


def new_model():
    model = build_model()
    model.load_state_dict(copy.deepcopy(init_state))
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.0)
    return model, optimizer


def batches(size):
    for i in range(0, len(X_train), size):
        yield X_train[i:i + size], y_train[i:i + size]


@torch.no_grad()
def evaluate(model):
    model.eval()
    correct = (model(X_test).argmax(dim=1) == y_test).sum().item()
    return correct, correct / len(y_test)


# ============================================================
# 2. A, B: 묶음마다 갱신
# ============================================================
def train_every_batch(batch_size, epochs=EPOCHS):
    model, optimizer = new_model()
    steps, seen, W_32 = 0, 0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in batches(batch_size):
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            steps += 1
            seen += len(xb)
            if seen == FULL_BATCH:
                W_32 = model[0].weight.detach().clone()
    return model, steps, W_32


# ============================================================
# 3. C: 기울기 누적
# ============================================================
def train_accumulate(micro_batch, accum_steps, epochs=EPOCHS, max_samples=None):
    model, optimizer = new_model()
    steps, seen, W_32 = 0, 0, None
    optimizer.zero_grad()
    for _ in range(epochs):
        model.train()
        for i, (xb, yb) in enumerate(batches(micro_batch), start=1):
            loss = criterion(model(xb), yb) / accum_steps
            loss.backward()
            seen += len(xb)
            if i % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                steps += 1
                if seen == FULL_BATCH:
                    W_32 = model[0].weight.detach().clone()
            if max_samples is not None and seen >= max_samples:
                return model, steps, W_32
    return model, steps, W_32


# ============================================================
# 4. A·B·C 실행 및 비교 (8장 제한)
# ============================================================
model_A, steps_A, W_A = train_every_batch(batch_size=32)
model_B, steps_B, W_B = train_every_batch(batch_size=8)
model_C, steps_C, W_C = train_accumulate(micro_batch=8, accum_steps=4)

print("=== A·B·C 비교 (8장 제한) ===")
print(f"{'방법':<4}{'A와의 최대 차이':>14}{'총 갱신':>8}{'정답 수':>12}{'정확도':>9}")
for name, model, steps, W in [("A", model_A, steps_A, W_A),
                              ("B", model_B, steps_B, W_B),
                              ("C", model_C, steps_C, W_C)]:
    diff = (W_A - W).abs().max().item()
    correct, acc = evaluate(model)
    print(f"{name:<4}{diff:>24.3e}{steps:>8}{correct:>8} / {len(y_test)}{acc:>9.4f}")



MICRO_D = 4
ACCUM_D = FULL_BATCH // MICRO_D

_, steps_D, W_D = train_accumulate(micro_batch=MICRO_D, accum_steps=ACCUM_D,
                                   epochs=1, max_samples=FULL_BATCH)

diff_D = (W_A - W_D).abs().max().item()
print(f"{'D':<4}{diff_D:>24.3e}{steps_D:>8}")
