import pandas as pd
from sklearn.cluster import KMeans

def load_and_cluster_data():
    # Load dataset
    df = pd.read_csv("Mall_Customers.csv")

    # Use relevant features for clustering (Age, Annual Income, Spending Score)
    X = df.iloc[:, [2, 3, 4]].values

    # Apply KMeans
    kmeans = KMeans(n_clusters=5, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X)

    return df, kmeans
