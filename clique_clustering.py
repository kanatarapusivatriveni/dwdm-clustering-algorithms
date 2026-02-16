import numpy as np
import matplotlib.pyplot as plt

def run_clique(data, customers, grid_size=5, min_points=1):
    #define grid boundaries
    x_bins = np.linspace(np.min(data[:, 0]), np.max(data[:, 0]), grid_size)#Annual income
    y_bins = np.linspace(np.min(data[:, 1]), np.max(data[:, 1]), grid_size)#Spending score

    labels = np.zeros(len(data), dtype=int)
    cluster_id = 0
    grid = {}

    # Divide into grid cells
    for i, (x, y) in enumerate(data):
        x_idx = np.digitize(x, x_bins) - 1
        y_idx = np.digitize(y, y_bins) - 1
        cell = (x_idx, y_idx)
        grid.setdefault(cell, []).append(i)

    # Assign clusters
    for points in grid.values():
        if len(points) >= min_points:
            for idx in points:
                labels[idx] = cluster_id
            cluster_id += 1
        else:
            for idx in points:
                labels[idx] = -1  # noise

    print("\n=== Grid-based: CLIQUE (Approximation) ===")
    for i, label in enumerate(labels):
        if label == -1:
            print(f"{customers[i]} → Noise")
        else:
            print(f"{customers[i]} → Cluster {label}")

    # Plot clusters
    unique_labels = set(labels)
    for label in unique_labels:
        if label == -1:
            plt.scatter(data[labels == label, 0], data[labels == label, 1],
                        c='black', label='Noise')
        else:
            plt.scatter(data[labels == label, 0], data[labels == label, 1],
                        label=f'Cluster {label}')
    plt.title("CLIQUE (Grid-based Approximation)")
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")
    plt.legend()
    plt.show()
