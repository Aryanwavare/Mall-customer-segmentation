import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load and inspect data
df = pd.read_csv("Mall_Customers.csv")
print(df.head())
print(df.info())
print("\nMissing values:\n", df.isnull().sum())

# 2. Select features (CustomerID and Gender are not used for clustering)
features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

# 3. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow method to justify k
inertias = []
k_range = range(1, 11)
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(k_range, inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method - Mall Customers")
plt.xticks(k_range)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("elbow_plot_mall.png", dpi=150)
plt.show()

# 5. K-Means (check the elbow plot; k=5 is the usual bend for this dataset)
K = 5
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 6. Summarize each cluster by its average values
summary = df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean().round(1)
print("\nCluster averages:\n", summary)

# 7. Label clusters from their averages
def label_group(income, spending):
    if income >= 70:
        income_label = "High Income"
    elif income >= 40:
        income_label = "Middle Income"
    else:
        income_label = "Low Income"

    if spending >= 60:
        spend_label = "High Spenders"
    elif spending >= 40:
        spend_label = "Medium Spenders"
    else:
        spend_label = "Low Spenders"

    return f"{income_label}, {spend_label}"

names = {
    c: label_group(row["Annual Income (k$)"], row["Spending Score (1-100)"])
    for c, row in summary.iterrows()
}
df["Segment"] = df["Cluster"].map(names)
print("\nCustomers per segment:\n", df["Segment"].value_counts())

# 8. Visualize: Income vs Spending, and Age vs Spending
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for c in sorted(df["Cluster"].unique()):
    subset = df[df["Cluster"] == c]
    axes[0].scatter(subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                    s=60, edgecolor="k", label=names[c])
    axes[1].scatter(subset["Age"], subset["Spending Score (1-100)"],
                    s=60, edgecolor="k", label=names[c])

axes[0].set_title("Annual Income vs. Spending Score")
axes[0].set_xlabel("Annual Income (k$)")
axes[0].set_ylabel("Spending Score (1-100)")
axes[0].legend(fontsize=8)

axes[1].set_title("Age vs. Spending Score")
axes[1].set_xlabel("Age")
axes[1].set_ylabel("Spending Score (1-100)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("segments_plot.png", dpi=150)
plt.show()

# 9. Save model and scaler
joblib.dump(kmeans, "mall_kmeans.joblib")
joblib.dump(scaler, "mall_scaler.joblib")

# 10. Predict segment for a new customer
loaded_kmeans = joblib.load("mall_kmeans.joblib")
loaded_scaler = joblib.load("mall_scaler.joblib")

new_customer = pd.DataFrame([[30, 70, 80]], columns=features)
cluster = loaded_kmeans.predict(loaded_scaler.transform(new_customer))[0]
print("\nNew customer segment:", names[cluster])