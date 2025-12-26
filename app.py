import pickle
import pandas as pd

with open("model/house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

print(" House Price Prediction System")

area = float(input("Enter area (sq ft): "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))
age = int(input("Enter age of house (years): "))

features = pd.DataFrame(
    [[area, bedrooms, bathrooms, age]],
    columns=['Area', 'Bedrooms', 'Bathrooms', 'Age']
)

price = model.predict(features)

print(f"\n Estimated House Price: ₹ {price[0]:,.2f}")
