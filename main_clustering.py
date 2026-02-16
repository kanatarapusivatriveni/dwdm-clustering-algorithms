import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

# ===============================
# Load dataset
# ===============================
df = pd.read_csv("customers.csv")
data = df[['AnnualIncome', 'SpendingScore']].values

# -------------------------------
# Helper function for plotting
# -------------------------------
def plot_clusters(data, labels, title):
    plt.figure(figsize=(6, 4))
    plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis', s=100)
    plt.title(title)
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score')
    plt.grid(True)
    plt.show()  # 👈 stays open until you manually close it

# ===============================
# 1️⃣ Partition-based: KMeans
# ===============================
kmeans = KMeans(n_clusters=3, random_state=0)
labels_kmeans = kmeans.fit_predict(data)
print("\n=== Partition-based: KMeans ===")
for i, label in enumerate(labels_kmeans):
    print(f"Customer {df.CustomerID[i]} → Cluster {label}")
plot_clusters(data, labels_kmeans, "KMeans Clustering")

# ===============================
# 2️⃣ Hierarchical (Agglomerative)
# ===============================
hier = AgglomerativeClustering(n_clusters=3)
labels_hier = hier.fit_predict(data)
print("\n=== Hierarchical (Agglomerative) ===")
for i, label in enumerate(labels_hier):
    print(f"Customer {df.CustomerID[i]} → Cluster {label}")
plot_clusters(data, labels_hier, "Hierarchical Clustering")

# ===============================
# 3️⃣ Density-based: DBSCAN
# ===============================
dbscan = DBSCAN(eps=10, min_samples=2)
labels_dbscan = dbscan.fit_predict(data)
print("\n=== Density-based: DBSCAN ===")
for i, label in enumerate(labels_dbscan):
    cluster_label = "Noise" if label == -1 else f"Cluster {label}"
    print(f"Customer {df.CustomerID[i]} → {cluster_label}")
plot_clusters(data, labels_dbscan, "DBSCAN Clustering")

# ===============================
# 4️⃣ Grid-based (CLIQUE-style)
# ===============================
def clique_like(data, grid_size=3):
    x_bins = np.linspace(min(data[:, 0]), max(data[:, 0]), grid_size)
    y_bins = np.linspace(min(data[:, 1]), max(data[:, 1]), grid_size)
    labels = np.zeros(len(data), dtype=int)
    for i, (x, y) in enumerate(data):
        x_bin = np.digitize(x, x_bins)
        y_bin = np.digitize(y, y_bins)
        labels[i] = (x_bin - 1) * grid_size + y_bin
    return labels

labels_clique = clique_like(data, grid_size=3)
print("\n=== Grid-based: CLIQUE-like ===")
for i, label in enumerate(labels_clique):
    print(f"Customer {df.CustomerID[i]} → Cluster {label}")
plot_clusters(data, labels_clique, "CLIQUE-like Grid Clustering")

print("\n All clustering methods executed successfully!")