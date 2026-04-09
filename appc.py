from flask import Flask, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("kmeans_customer_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    with open("index.html", "r") as file:
        return file.read()

@app.route('/predict', methods=['POST'])
def predict():
    income = float(request.form['income'])
    age = float(request.form['age'])
    spending = float(request.form['spending'])
    kids = float(request.form['kids'])
    recency = float(request.form['recency'])
    purchases = float(request.form['purchases'])

    data = np.array([[income, age, spending, kids, recency, purchases]])
    scaled_data = scaler.transform(data)

    cluster = model.predict(scaled_data)

    return f"<h2>Customer belongs to Cluster {cluster[0]}</h2>"

if __name__ == "__main__":
    app.run(debug=True)