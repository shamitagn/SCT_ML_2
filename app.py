from flask import Flask, render_template, request
import sqlite3
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Database setup
DB_FILE = "history.db"
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age REAL,
            gender INTEGER,
            income REAL,
            score REAL,
            cluster INTEGER
        )
    """)
    conn.commit()
    conn.close()

init_db()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/form")
def form():
    return render_template("form.html")

@app.route("/predict", methods=["POST"])
def predict():
    age = float(request.form["age"])
    gender = 1 if request.form["gender"] == "Male" else 0
    income = float(request.form["income"])
    score = float(request.form["score"])

    features = np.array([[age, gender, income, score]])
    cluster = int(model.predict(features)[0])

    # Save prediction in DB
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("INSERT INTO history (age, gender, income, score, cluster) VALUES (?, ?, ?, ?, ?)",
              (age, gender, income, score, cluster))
    conn.commit()
    conn.close()

    # Generate prediction chart
    plt.figure(figsize=(5, 4))
    plt.scatter(income, score, color="purple", s=100, label=f"Cluster {cluster}")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.title("Prediction Point")
    plt.legend()
    chart_path = os.path.join("static", "prediction_chart.png")
    plt.savefig(chart_path)
    plt.close()

    return render_template("result.html", cluster=cluster)

@app.route("/history")
def history():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT age, gender, income, score, cluster FROM history")
    rows = c.fetchall()
    conn.close()
    return render_template("history.html", history=rows)

@app.route("/clusters")
def clusters():
    df = pd.read_csv("Mall_Customers.csv")
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
    X = df[['Age', 'Gender', 'Annual Income (k$)', 'Spending Score (1-100)']].values

    # Predict cluster labels
    y_kmeans = model.predict(X)

    # Plot clusters (income vs score for visualization)
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 2], X[:, 3], c=y_kmeans, cmap="viridis", s=50)
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.title("Customer Segments")
    chart_path = os.path.join("static", "clusters.png")
    plt.savefig(chart_path)
    plt.close()

    return render_template("clusters.html")

if __name__ == "__main__":
    app.run(debug=True)
