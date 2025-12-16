from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model & scaler
model = joblib.load("walkrun_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get inputs as strings (for displaying back)
    x_acc = request.form["x_acc"]
    y_acc = request.form["y_acc"]
    z_acc = request.form["z_acc"]
    x_gyro = request.form["x_gyro"]
    y_gyro = request.form["y_gyro"]
    z_gyro = request.form["z_gyro"]

    # Convert to float for model
    features = [
        float(x_acc), float(y_acc), float(z_acc),
        float(x_gyro), float(y_gyro), float(z_gyro)
    ]

    features_np = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features_np)

    prediction = model.predict(features_scaled)[0]
    result = "RUNNING 🏃" if prediction == 1 else "WALKING 🚶"

    # Send everything back to UI
    return render_template(
        "index.html",
        prediction=result,
        x_acc=x_acc,
        y_acc=y_acc,
        z_acc=z_acc,
        x_gyro=x_gyro,
        y_gyro=y_gyro,
        z_gyro=z_gyro
    )

if __name__ == "__main__":
    app.run(debug=True)
