import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load DEG results
deg = pd.read_csv(
    "../results/TNBC_DEGs.csv",
    index_col=0
)

# Create volcano plot variables
deg["neglog10"] = -np.log10(deg["adj.P.Val"])

# Significant genes
sig = (
    (deg["adj.P.Val"] < 0.05)
    &
    (abs(deg["logFC"]) > 1)
)

plt.figure(figsize=(8,6))

# Non-significant
plt.scatter(
    deg.loc[~sig,"logFC"],
    deg.loc[~sig,"neglog10"],
    alpha=0.4,
    s=10
)

# Significant
plt.scatter(
    deg.loc[sig,"logFC"],
    deg.loc[sig,"neglog10"],
    alpha=0.8,
    s=12
)

plt.axvline(-1, linestyle="--")
plt.axvline(1, linestyle="--")
plt.axhline(-np.log10(0.05), linestyle="--")

plt.xlabel("log2 Fold Change")
plt.ylabel("-log10 Adjusted P-value")
plt.title("TNBC vs Normal Volcano Plot")

plt.tight_layout()

plt.savefig(
    "../figures/volcano_plot.png",
    dpi=300,
    bbox_inches="tight"
)

print("Volcano plot saved")
print("Significant genes:", sig.sum())
