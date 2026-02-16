import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def run_kmeans(data, customers):#(15,39)
    kmeans = KMeans(n_clusters=3, random_state=0)
    labels = kmeans.fit_predict(data)

    print("\n=== Partition-based: KMeans ===")
    for i, label in enumerate(labels):
        print(f"{customers[i]} → Cluster {label}")

    plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis', s=80, edgecolors='black')
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
                c='red', marker='X', s=200, label='Centroids')
    plt.title("KMeans Clustering")
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")
    plt.legend()
    plt.show()
