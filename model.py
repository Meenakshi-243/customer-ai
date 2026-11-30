import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("mall_customers.csv")

print("Dataset Loaded Successfully")
print(df.head())


# ==========================================
# SELECT FEATURES
# ==========================================

features = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

X = df[features]


# ==========================================
# SCALE DATA
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================
# TRAIN K-MEANS MODEL
# ==========================================

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print("Clustering Completed")


# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved as kmeans_model.pkl")
print("Scaler saved as scaler.pkl")


# ==========================================
# SAVE CLUSTER VISUALIZATION
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="rainbow"
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")

plt.savefig("clusters.png")

print("Cluster image saved successfully")