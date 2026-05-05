from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        data = np.array([features])

        data_scaled = scaler.transform(data)
        result = model.predict(data_scaled)

        if result[0] == 1:
            output = "⚠️ High Risk of Heart Disease"
        else:
            output = "✅ Low Risk of Heart Disease"

        return render_template("index.html", prediction_text=output)

    except Exception as e:
        return render_template("index.html", prediction_text="Error: Check Inputs")

if __name__ == "__main__":
    app.run(debug=True)