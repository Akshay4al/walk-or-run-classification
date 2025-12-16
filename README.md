🚶‍♂️🏃 Walk vs Run Activity Prediction – Flask REST API
📌 Project Overview

This project predicts whether a person is Walking or Running using wearable sensor data.
A machine learning model (XGBoost) is trained on accelerometer and gyroscope readings and deployed as a Flask REST API for real-time inference.

The API accepts sensor values in JSON format and returns the predicted activity.

🧠 Machine Learning Approach

Algorithms tried: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting

Final model: XGBoost (after hyperparameter tuning)

Preprocessing: StandardScaler

Evaluation: Accuracy, Precision, Recall, F1-Score

Deployment: Flask REST API

📂 Project Structure

walkrun-flask-api/
│

├── app.py                  # Flask API

├── walkrun_model.pkl       # Trained XGBoost model

├── scaler.pkl              # StandardScaler

├── requirements.txt        # Dependencies

└── README.md               # Project documentation

🔢 Input Features

The model expects 7 features in the following order:

acc_x – Acceleration in X direction

acc_y – Acceleration in Y direction

acc_z – Acceleration in Z direction

gyro_x – Gyroscope X

gyro_y – Gyroscope Y

gyro_z – Gyroscope Z


⚙️ Installation & Setup

1️⃣ Clone the Repository
git clone https://github.com/<your-username>/walkrun-flask-api.git
cd walkrun-flask-api

2️⃣ Install Dependencies
pip install -r requirements.txt

▶️ Run the Flask API
python app.py


Server will start at:

http://127.0.0.1:5000/

🔗 API Endpoints
🏠 Home

GET /

Walk vs Run Prediction API is running

🔮 Predict Activity

POST /predict

Request Body (JSON)

{
  "features": [0.12, -0.45, 1.23, 0.88, -0.67, 0.34]
}

Response

{
  "prediction": "Walking"
}


or

{
  "prediction": "Running"
}

🧪 Testing the API

Tested locally using Postman

Validated predictions in Google Colab before deployment

☁️ Deployment

The Flask API can be deployed on:

Render

Railway

AWS EC2

Azure App Service

🧠 Key Learnings

End-to-end ML pipeline (EDA → Modeling → Deployment)

Model serialization using joblib

REST API development using Flask

Feature consistency between training and inference

Real-world deployment readiness

👨‍💻 Author

Akshay Kumar H
