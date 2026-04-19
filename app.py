from flask import Flask, request, jsonify
from model import predict_sales

app = Flask(__name__)

@app.route('/')
def home():
    return "Sales Prediction API Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        prediction = predict_sales(data)
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)