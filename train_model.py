import pandas as pd
from sklearn.cluster import KMeans
import pickle

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Encode Gender (Male=1, Female=0)
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Select 4 features
X = df[['Age', 'Gender', 'Annual Income (k$)', 'Spending Score (1-100)']]

# Train model
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)

# Save trained model
pickle.dump(kmeans, open("model.pkl", "wb"))

print("✅ Model trained with Age, Gender, Income, Score and saved as model.pkl")
