# Component 4: K-Means Customer Segmentation (Report-Safe Version)

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Excel file
df = pd.read_excel("Online Retail.xlsx")

# 2. Prepare RFM dataset
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

if 'TotalAmount' not in df.columns:
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

# Filter invalid data
df = df[df['CustomerID'].notnull() & (df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
df['CustomerID'] = df['CustomerID'].astype(int)

# Snapshot date
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalAmount': 'sum'
})

rfm.rename(columns={'InvoiceDate':'Recency', 'InvoiceNo':'Frequency', 'TotalAmount':'Monetary'}, inplace=True)

# 3. Standardize data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# 4. Elbow method (optional)
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(rfm_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11), wcss, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.show()

# 5. K-Means clustering
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# 6. Map descriptive labels (optional, does not change numeric data)
cluster_labels = {}
cluster_mean = rfm.groupby('Cluster')[['Recency','Frequency','Monetary']].mean()
for i, row in cluster_mean.iterrows():
    if row['Recency'] > 100 and row['Frequency'] < 5:
        cluster_labels[i] = 'Inactive'
    elif row['Monetary'] > 5000 and row['Frequency'] > 50:
        cluster_labels[i] = 'Loyal'
    else:
        cluster_labels[i] = 'Occasional'

rfm['Segment'] = rfm['Cluster'].map(cluster_labels)

# 7. Summary table (optional for report)
print("Counts per Segment:")
print(rfm['Segment'].value_counts())
print("\nMean RFM values per Segment:")
print(rfm.groupby('Segment')[['Recency','Frequency','Monetary']].mean().round(1))

# 8. Scatter plots (same as original, no centroids, same colors)
plt.figure(figsize=(8,6))
plt.scatter(rfm['Frequency'], rfm['Monetary'], c=rfm['Cluster'])
plt.xlabel('Frequency')
plt.ylabel('Monetary')
plt.title('Customer Segments (Frequency vs Monetary)')
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(rfm['Recency'], rfm['Monetary'], c=rfm['Cluster'])
plt.xlabel('Recency')
plt.ylabel('Monetary')
plt.title('Customer Segments (Recency vs Monetary)')
plt.show()

# 9. Bar plot: Average Monetary per Cluster (numeric clusters, same as before)
rfm.groupby('Cluster')['Monetary'].mean().plot(kind='bar')
plt.xlabel('Cluster')
plt.ylabel('Average Monetary Value')
plt.title('Average Spending per Customer Segment')
plt.show()

# 10. Boxplot: Frequency per Cluster (numeric clusters)
rfm.boxplot(column='Frequency', by='Cluster')
plt.title('Purchase Frequency by Cluster')
plt.suptitle('')
plt.xlabel('Cluster')
plt.ylabel('Frequency')
plt.show()
