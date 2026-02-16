import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

def run_dbscan(data, customers):
    dbscan = DBSCAN(eps=5, min_samples=2)
    labels = dbscan.fit_predict(data)

    print("\n=== Density-based: DBSCAN ===")
    for i, label in enumerate(labels):
        if label == -1:
            print(f"{customers[i]} → Noise")
        else:
            print(f"{customers[i]} → Cluster {label}")

    unique_labels = set(labels)
    for label in unique_labels:
        if label == -1:
            plt.scatter(data[labels == label, 0], data[labels == label, 1], c='black', label='Noise')
        else:
            plt.scatter(data[labels == label, 0], data[labels == label, 1],
                        label=f'Cluster {label}')
    plt.title("DBSCAN Clustering")
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")
    plt.legend()
    plt.show()
