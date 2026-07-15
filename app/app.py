from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load Model and Scaler
model = joblib.load("floods.save")
scaler = joblib.load("transform.save")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def prediction():

    Temp = float(request.form["Temp"])
    Humidity = float(request.form["Humidity"])
    Cloud_Cover = float(request.form["Cloud Cover"])
    ANNUAL = float(request.form["ANNUAL"])
    Jan_Feb = float(request.form["Jan-Feb"])
    Mar_May = float(request.form["Mar-May"])
    Jun_Sep = float(request.form["Jun-Sep"])
    Oct_Dec = float(request.form["Oct-Dec"])
    avgjune = float(request.form["avgjune"])
    sub = float(request.form["sub"])

    values = np.array([[
        Temp,
        Humidity,
        Cloud_Cover,
        ANNUAL,
        Jan_Feb,
        Mar_May,
        Jun_Sep,
        Oct_Dec,
        avgjune,
        sub
    ]])

    values = scaler.transform(values)

    prediction = model.predict(values)

    if prediction[0] == 1:
        return render_template("chance.html")
    else:
        return render_template("no_chance.html")


if __name__ == "__main__":
    app.run(debug=True)