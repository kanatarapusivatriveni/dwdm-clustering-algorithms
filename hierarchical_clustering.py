import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering

def run_hierarchical(data, customers):
    model = AgglomerativeClustering(n_clusters=3)
    labels = model.fit_predict(data)

    print("\n=== Hierarchical (Agglomerative) ===")
    for i, label in enumerate(labels):
        print(f"{customers[i]} → Cluster {label}")

    plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='rainbow', s=80, edgecolors='black')
    plt.title("Hierarchical Clustering")
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")
    plt.show()
