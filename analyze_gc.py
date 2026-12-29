
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
path = base / "compare_results" / "train_split.csv"

df = pd.read_csv(path)

# DNA 서열의 GC 비율 계산
df["GC"] = df["sequence"].apply(
    lambda s: (s.count("G") + s.count("C")) / len(s)
)

# GC 비율을 0.05 간격으로 구간화
df["GC_bin"] = pd.cut(
    df["GC"],
    bins=np.linspace(0, 1, 21),
    include_lowest=True
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for host, name, ax in [
    (0, "Leaf", axes[0]),
    (1, "Proto", axes[1])
]:
    subset = df[df["host"] == host]

    summary = (
        subset.groupby("GC_bin", observed=True)
        .agg(
            mean_activity=("enrichment", "mean"),
            count=("enrichment", "size"),
            mean_gc=("GC", "mean")
        )
        .reset_index()
    )

    # 표본이 너무 적은 구간 제외
    summary = summary[summary["count"] >= 50]

    ax.plot(
        summary["mean_gc"],
        summary["mean_activity"],
        marker="o"
    )

    ax.set_title(name)
    ax.set_xlabel("GC content")
    ax.set_ylabel("Mean promoter activity")
    ax.grid(alpha=0.3)

    print(f"\n{name} GC-activity summary")
    print(
        summary[["mean_gc", "mean_activity", "count"]]
        .to_string(index=False)
    )

plt.tight_layout()
plt.savefig(
    base / "compare_results" / "gc_activity.png",
    dpi=200
)
plt.show()
