
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr, pearsonr

# ==================================
# 1. 설정
# ==================================
SEED = 42
EPOCHS = 60
BATCH_SIZE = 128
LR = 0.0005
PATIENCE = 8

base = Path(__file__).resolve().parent
outdir = base / "compare_results"
outdir.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device, flush=True)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ==================================
# 2. 두 숙주 데이터 불러오기
# ==================================
def find_file(name):
    files = list(base.rglob(name))
    if not files:
        raise FileNotFoundError(name)
    return files[0]

frames = []

for host, suffix in [(0, "leaf"), (1, "proto")]:
    for split in ["train", "test"]:
        path = find_file(f"CNN_{split}_{suffix}.tsv")
        df = pd.read_csv(path, sep="\t")
        df["host"] = host
        frames.append(df)

data = pd.concat(frames, ignore_index=True)

data["sequence"] = (
    data["sequence"].astype("string").str.upper()
)
data["enrichment"] = pd.to_numeric(
    data["enrichment"], errors="coerce"
)

data = data.dropna(subset=["sequence", "enrichment"])
data = data[
    data["sequence"].str.fullmatch("[ACGT]{170}").fillna(False)
]
data = data[np.isfinite(data["enrichment"])].copy()

# 동일 숙주·동일 DNA의 반복 행은 평균 처리
# 서로 다른 숙주의 활성값은 절대 합치지 않음
data = data.groupby(
    ["sequence", "host"], as_index=False
)["enrichment"].mean()

print("전체 데이터:", len(data))
print("Leaf:", sum(data.host == 0))
print("Proto:", sum(data.host == 1))

# ==================================
# 3. 고정된 데이터 분할
# ==================================
# 동일 DNA는 반드시 같은 분할에 포함
splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.1, random_state=42
)

trainval_idx, test_idx = next(
    splitter.split(data, groups=data["sequence"])
)

trainval = data.iloc[trainval_idx].copy()
test = data.iloc[test_idx].copy()

splitter2 = GroupShuffleSplit(
    n_splits=1, test_size=1/9, random_state=43
)

train_idx, val_idx = next(
    splitter2.split(
        trainval,
        groups=trainval["sequence"]
    )
)

train = trainval.iloc[train_idx].copy()
val = trainval.iloc[val_idx].copy()

print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))

# 세 모델에 공통으로 사용할 데이터 분할 저장
for name, df in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    df.to_csv(
        outdir / f"{name}_split.csv",
        index=False
    )

# ==================================
# 4. 타깃 표준화
# ==================================
# 반드시 학습 데이터 통계만 사용
stats = {}

for host in [0, 1]:
    y = train.loc[
        train.host == host, "enrichment"
    ].to_numpy()

    stats[host] = (float(y.mean()), float(y.std()))

def normalize(df):
    y = df.enrichment.to_numpy(dtype=np.float32)
    h = df.host.to_numpy()
    result = np.empty_like(y)

    for host in [0, 1]:
        mean, std = stats[host]
        result[h == host] = (
            y[h == host] - mean
        ) / max(std, 1e-8)

    return result

# ==================================
# 5. DNA One-hot encoding
# ==================================
mapping = {"A": 0, "C": 1, "G": 2, "T": 3}

def encode(sequences):
    x = np.zeros(
        (len(sequences), 4, 170),
        dtype=np.float32
    )

    for i, seq in enumerate(sequences):
        for j, base in enumerate(seq):
            x[i, mapping[base], j] = 1.0

    return x

def make_loader(df, shuffle=False):
    dataset = TensorDataset(
        torch.from_numpy(encode(df.sequence)),
        torch.tensor(
            df.host.to_numpy(dtype=np.float32)
        ).reshape(-1, 1),
        torch.from_numpy(normalize(df))
    )

    return DataLoader(
        dataset, batch_size=BATCH_SIZE,
        shuffle=shuffle
    )

train_loader = make_loader(train, True)
val_loader = make_loader(val)
test_loader = make_loader(test)

# ==================================
# 6. 공통 CNN 구조
# ==================================

class CNN(nn.Module):
    def __init__(self, use_host, use_gcdev=False):
        super().__init__()
        self.use_host = use_host
        self.use_gcdev = use_gcdev

        self.features = nn.Sequential(
            nn.Conv1d(4, 128, 13, padding=6),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.15),

            nn.Conv1d(128, 128, 7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.15),

            nn.AdaptiveAvgPool1d(8),
            nn.Flatten()
        )

        input_size = 1024 + int(use_host) + int(use_gcdev)

        self.head = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, dna, host):
        features = self.features(dna)
        inputs = [features]

        if self.use_host:
            inputs.append(host)

        if self.use_gcdev:
            # One-hot DNA에서 GC 함량 계산
            gc_content = (
                dna[:, 1, :].sum(dim=1, keepdim=True)
                + dna[:, 2, :].sum(dim=1, keepdim=True)
            ) / 170.0

            # 숙주별 GC 기준값 (예비 실험)
            gc_reference = torch.where(
                host < 0.5,
                torch.full_like(host, 0.23),
                torch.full_like(host, 0.50)
            )

            gc_dev = torch.abs(gc_content - gc_reference)
            inputs.append(gc_dev)

        combined = torch.cat(inputs, dim=1)

        return self.head(combined).squeeze(1)

# ==================================
# 7. 학습 함수
# ==================================
def run_experiment(name, use_host, use_gcdev=False):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = CNN(use_host, use_gcdev).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.001
    )

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    wait = 0
    history = []

    print(f"\n===== {name} 학습 시작 =====", flush=True)

    for epoch in range(EPOCHS):
        model.train()
        train_sum = 0

        for dna, host, y in train_loader:
            dna = dna.to(device)
            host = host.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(dna, host)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            train_sum += loss.item() * len(dna)

        model.eval()
        val_sum = 0

        with torch.no_grad():
            for dna, host, y in val_loader:
                dna = dna.to(device)
                host = host.to(device)
                y = y.to(device)

                pred = model(dna, host)
                val_sum += (
                    criterion(pred, y).item() * len(dna)
                )

        tl = train_sum / len(train_loader.dataset)
        vl = val_sum / len(val_loader.dataset)

        history.append((tl, vl))

        print(
            f"{name} Epoch {epoch+1:02d} | "
            f"Train {tl:.4f} | Val {vl:.4f}",
            flush=True
        )

       
        if vl < best_loss:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            print("Early stopping")
            break

    model.load_state_dict(best_state)
    model.eval()

    # ==================================
    # 8. 최종 테스트
    # ==================================
    preds = []
    hosts = []

    with torch.no_grad():
        for dna, host, y in test_loader:
            pred = model(
                dna.to(device),
                host.to(device)
            ).cpu().numpy()

            preds.extend(pred)
            hosts.extend(host.numpy().flatten())

    preds = np.array(preds)
    hosts = np.array(hosts, dtype=int)

    for host in [0, 1]:
        mask = hosts == host
        mean, std = stats[host]
        preds[mask] = preds[mask] * std + mean

    actual = test.enrichment.to_numpy()
    results = []

    for host, label in [(0, "Leaf"), (1, "Proto")]:
        mask = hosts == host
        yt = actual[mask]
        yp = preds[mask]

        results.append({
            "model": name,
            "host": label,
            "n": int(mask.sum()),
            "Spearman": spearmanr(yt, yp).statistic,
            "Pearson": pearsonr(yt, yp).statistic,
            "R2": r2_score(yt, yp),
            "RMSE": np.sqrt(mean_squared_error(yt, yp))
        })

    # 모델 및 학습 그래프 저장
    torch.save(
        model.state_dict(),
        outdir / f"{name}.pth"
    )

    hist = np.array(history)

    plt.figure(figsize=(8, 5))
    plt.plot(hist[:, 0], label="Train")
    plt.plot(hist[:, 1], label="Validation")
    plt.title(name)
    plt.xlabel("Epoch")
    plt.ylabel("Normalized MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{name}_loss.png", dpi=200)
    plt.close()

    return results

# ==================================
# 9. M3
# ==================================

# M3만 학습
results = run_experiment(
    "M3_host_gcdev",
    use_host=True,
    use_gcdev=True
)

result_df = pd.DataFrame(results)

print("\n========== M3 최종 결과 ==========")
print(result_df.to_string(index=False))

result_df.to_csv(
    outdir / "M3_model_comparison.csv",
    index=False
)

print("\nM3 학습 완료!")
