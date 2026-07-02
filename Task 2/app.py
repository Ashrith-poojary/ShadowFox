from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    year = int(request.form["year"])
    present_price = float(request.form["present_price"])
    kms_driven = int(request.form["kms_driven"])
    owner = int(request.form["owner"])

    fuel = request.form["fuel"]
    seller = request.form["seller"]
    transmission = request.form["transmission"]

    car_age = 2025 - year

    data = {
        "Present_Price": present_price,
        "Kms_Driven": kms_driven,
        "Owner": owner,
        "Car_Age": car_age
    }

    for col in columns:
        if col not in data:
            data[col] = 0

    fuel_col = f"Fuel_Type_{fuel}"
    seller_col = f"Seller_Type_{seller}"
    transmission_col = f"Transmission_{transmission}"

    if fuel_col in data:
        data[fuel_col] = 1

    if seller_col in data:
        data[seller_col] = 1

    if transmission_col in data:
        data[transmission_col] = 1

    final_df = pd.DataFrame([data])

    prediction = model.predict(final_df)[0]

    return render_template(
        "index.html",
        prediction_text=f"Estimated Selling Price: ₹ {round(prediction,2)} Lakhs"
    )

if __name__ == "__main__":
    app.run(debug=True)