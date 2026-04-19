import joblib
import numpy as np

model = joblib.load("model.pkl")
le_category = joblib.load("le_category.pkl")
le_subcategory = joblib.load("le_subcategory.pkl")
le_region = joblib.load("le_region.pkl")

def predict_sales(data):
    category = le_category.transform([data['category']])[0]
    subcategory = le_subcategory.transform([data['subcategory']])[0]
    region = le_region.transform([data['region']])[0]

    features = np.array([[
        category,
        subcategory,
        region,
        data['day'],
        data['month'],
        data['year']
    ]])

    prediction = model.predict(features)
    return prediction.tolist()