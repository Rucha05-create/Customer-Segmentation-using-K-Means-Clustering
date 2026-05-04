import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

income = [15, 20, 25, 30, 40, 50, 60, 70, 80, 90]
spending = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80]

data = pd.DataFrame({"Income": income, "Spending": spending})

X = data[["Income", "Spending"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for i in range(1, 6):
    kmeans = KMeans(n_clusters=i, random_state=0, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 6), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
labels = kmeans.fit_predict(X_scaled)

data["Cluster"] = labels

plt.scatter(data["Income"], data["Spending"], c=labels)
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200)

plt.xlabel("Income")
plt.ylabel("Spending")
plt.title("Customer Segmentation")
plt.show()

print(data)