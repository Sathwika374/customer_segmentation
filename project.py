# ============================================================
# CUSTOMER SEGMENTATION PROJECT
# Thiranex - Skill Development & Future Tech
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1 - LOAD DATA
# ============================================================
print("Loading data...")
df = pd.read_csv('Mall_Customers.csv')

# Rename columns for easier use
df.columns = ['CustomerID', 'Gender', 'Age', 'Income', 'SpendingScore']

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nBasic statistics:")
print(df.describe())

# ============================================================
# STEP 2 - PREPARE DATA FOR CLUSTERING
# ============================================================
print("\nPreparing data for clustering...")

# Use Income and Spending Score for clustering
X = df[['Income', 'SpendingScore']].values

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# STEP 3 - FIND BEST NUMBER OF CLUSTERS (Elbow Method)
# ============================================================
print("Finding optimal number of clusters...")

inertia = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia, marker='o', color='steelblue', linewidth=2, markersize=8)
plt.title('Elbow Method - Finding Optimal K', fontsize=14, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.xticks(K_range)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('1_elbow_curve.png', dpi=150)
plt.show()
print("Saved: 1_elbow_curve.png")

# ============================================================
# STEP 4 - APPLY K-MEANS WITH K=5
# ============================================================
print("\nApplying K-Means clustering with K=5...")

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Cluster names based on behavior
cluster_names = {
    0: 'Budget Conscious',
    1: 'High Earners\nLow Spenders',
    2: 'Mid Segment',
    3: 'Low Earners\nHigh Spenders',
    4: 'Premium Customers'
}

df['Segment'] = df['Cluster'].map(cluster_names)
print("Clustering done!")
print("\nCustomers per segment:")
print(df['Cluster'].value_counts().sort_index())

# ============================================================
# STEP 5 - VISUALIZE CLUSTERS (Scatter Plot)
# ============================================================
print("\nCreating visualizations...")

colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

plt.figure(figsize=(10, 7))
for i in range(5):
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(cluster_data['Income'], cluster_data['SpendingScore'],
                c=colors[i], label=cluster_names[i].replace('\n', ' '),
                s=80, alpha=0.7, edgecolors='white', linewidth=0.5)

# Plot cluster centers (unscaled)
centers_unscaled = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers_unscaled[:, 0], centers_unscaled[:, 1],
            c='black', marker='X', s=200, zorder=5, label='Cluster Centers')

plt.title('Customer Segmentation\nIncome vs Spending Score', fontsize=14, fontweight='bold')
plt.xlabel('Annual Income (k$)', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.legend(loc='upper left', fontsize=9)
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig('2_customer_clusters.png', dpi=150)
plt.show()
print("Saved: 2_customer_clusters.png")

# ============================================================
# STEP 6 - ANALYZE PURCHASE PATTERNS
# ============================================================

# Bar chart - customers per segment
plt.figure(figsize=(9, 5))
segment_counts = df['Cluster'].value_counts().sort_index()
bars = plt.bar(
    [cluster_names[i].replace('\n', ' ') for i in segment_counts.index],
    segment_counts.values,
    color=colors,
    edgecolor='white',
    linewidth=1.2
)
for bar, val in zip(bars, segment_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha='center', va='bottom', fontweight='bold')

plt.title('Number of Customers per Segment', fontsize=14, fontweight='bold')
plt.xlabel('Segment')
plt.ylabel('Number of Customers')
plt.xticks(fontsize=9)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('3_customers_per_segment.png', dpi=150)
plt.show()
print("Saved: 3_customers_per_segment.png")

# ============================================================
# STEP 7 - SEGMENT CHARACTERISTICS (Heatmap)
# ============================================================

segment_profile = df.groupby('Cluster')[['Age', 'Income', 'SpendingScore']].mean().round(1)
segment_profile.index = [cluster_names[i].replace('\n', ' ') for i in segment_profile.index]

plt.figure(figsize=(8, 5))
sns.heatmap(segment_profile, annot=True, fmt='.1f', cmap='YlOrRd',
            linewidths=0.5, cbar_kws={'label': 'Value'})
plt.title('Segment Characteristics Heatmap\n(Average Values per Segment)',
          fontsize=13, fontweight='bold')
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig('4_segment_heatmap.png', dpi=150)
plt.show()
print("Saved: 4_segment_heatmap.png")

# ============================================================
# STEP 8 - GENDER DISTRIBUTION PER SEGMENT
# ============================================================

gender_seg = df.groupby(['Cluster', 'Gender']).size().unstack(fill_value=0)
gender_seg.index = [cluster_names[i].replace('\n', ' ') for i in gender_seg.index]

gender_seg.plot(kind='bar', figsize=(9, 5), color=['#e91e8c', '#1e90ff'],
                edgecolor='white', linewidth=0.8)
plt.title('Gender Distribution per Segment', fontsize=14, fontweight='bold')
plt.xlabel('Segment')
plt.ylabel('Number of Customers')
plt.xticks(rotation=15, fontsize=9)
plt.legend(title='Gender')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('5_gender_distribution.png', dpi=150)
plt.show()
print("Saved: 5_gender_distribution.png")

# ============================================================
# STEP 9 - FINAL SUMMARY REPORT
# ============================================================

print("\n" + "="*55)
print("      CUSTOMER SEGMENTATION - FINAL REPORT")
print("="*55)

for i in range(5):
    seg_data = df[df['Cluster'] == i]
    name = cluster_names[i].replace('\n', ' ')
    print(f"\nSegment {i+1}: {name}")
    print(f"  Customers     : {len(seg_data)}")
    print(f"  Avg Age       : {seg_data['Age'].mean():.1f} years")
    print(f"  Avg Income    : ${seg_data['Income'].mean():.1f}k")
    print(f"  Avg Spending  : {seg_data['SpendingScore'].mean():.1f}/100")
    print(f"  Gender split  : {seg_data['Gender'].value_counts().to_dict()}")

print("\n" + "="*55)
print("All charts saved as PNG files in your project folder.")
print("Project completed successfully!")
print("="*55)