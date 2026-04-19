import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# Load data
df = pd.read_csv("sales.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("Columns:", df.columns)

# Convert date
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

# Feature Engineering
df['day'] = df['Order Date'].dt.day
df['month'] = df['Order Date'].dt.month
df['year'] = df['Order Date'].dt.year

# Encode categorical columns
le_category = LabelEncoder()
le_subcategory = LabelEncoder()
le_region = LabelEncoder()

df['Category_enc'] = le_category.fit_transform(df['Category'])
df['SubCategory_enc'] = le_subcategory.fit_transform(df['Sub-Category'])
df['Region_enc'] = le_region.fit_transform(df['Region'])

# Features & Target
X = df[['Category_enc', 'SubCategory_enc', 'Region_enc', 'day', 'month', 'year']]
y = df['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save everything
joblib.dump(model, "model.pkl")
joblib.dump(le_category, "le_category.pkl")
joblib.dump(le_subcategory, "le_subcategory.pkl")
joblib.dump(le_region, "le_region.pkl")

print("✅ Model trained successfully!")