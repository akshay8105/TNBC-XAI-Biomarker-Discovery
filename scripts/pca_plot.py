import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

expr = pd.read_csv(
    "../results/Expression_Matrix.csv",
    index_col=0
)

labels = pd.read_csv(
    "../results/Sample_Labels.csv"
)

X = expr.T

pca = PCA(n_components=2)

pcs = pca.fit_transform(X)

plt.figure(figsize=(7,6))

for grp in ["TNBC","Normal"]:

    idx = labels["Group"] == grp

    plt.scatter(
        pcs[idx,0],
        pcs[idx,1],
        label=grp,
        alpha=0.8
    )

plt.xlabel("PC1")
plt.ylabel("PC2")

plt.title("PCA of TNBC Samples")

plt.legend()

plt.tight_layout()

plt.savefig(
    "../figures/PCA_plot.png",
    dpi=300
)

print("PCA Plot Saved")
