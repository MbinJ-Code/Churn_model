import joblib
from flask import Flask, jsonify, request
import pandas as pd

app = Flask("__app__")
model = joblib.load('model_churn_flask.joblib')

@app.route('/predict', methods=['POST', 'GET'])
def predict():
    try:
     data = request.get_json()
     data = pd.DataFrame(data, index=[0])
     if 'TotalCharges' in data.columns:
      data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
     prediction = model.predict(data)
     probabilities = model.predict_proba(data)
     return jsonify({'prediction': prediction.tolist()[0], 'probabilities': {"No": f"{probabilities.tolist()[0][0]:.2f}", "Yes": f"{probabilities.tolist()[0][1]:.2f}"}})
    except Exception as e:
     return jsonify({'error': str(e)}), 400
if __name__ == "__main__":
    app.run(debug=True)