import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaboost.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Numeric inputs: name -> (label, min, max, step)
NUMERIC = {
    "Age": ("Age (years)", 1, 120, 1),
    "RestingBP": ("Resting BP (mm Hg)", 50, 250, 1),
    "Cholesterol": ("Cholesterol (mg/dl)", 0, 700, 1),
    "MaxHR": ("Max heart rate", 50, 250, 1),
    "Oldpeak": ("Oldpeak (ST depression)", -3, 7, 0.1),
}

# Categorical inputs: name -> (label, {option text: encoded value})
# These codes must match the encoding used during training.
CATEGORICAL = {
    "Gender": ("Gender", {"Female": 0, "Male": 1}),
    "ChestPainType": ("Chest pain type", {
        "Asymptomatic (ASY)": 0, "Atypical angina (ATA)": 1,
        "Non-anginal pain (NAP)": 2, "Typical angina (TA)": 3}),
    "FastingBS": ("Fasting blood sugar > 120 mg/dl", {"No": 0, "Yes": 1}),
    "RestingECG": ("Resting ECG", {"LVH": 0, "Normal": 1, "ST": 2}),
    "ExerciseAngina": ("Exercise-induced angina", {"No": 0, "Yes": 1}),
    "ST_Slope": ("ST slope", {"Down": 0, "Flat": 1, "Up": 2}),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart Disease Prediction</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 480px; margin: 2rem auto; padding: 0 1rem; }
  label { display: block; margin-top: .8rem; }
  input, select, button { width: 100%; padding: .5rem; box-sizing: border-box; }
  button { margin-top: 1.2rem; }
  .result { padding: .8rem; border: 1px solid #888; border-radius: 6px; }
</style>
</head>
<body>
  <h1>Heart Disease Prediction</h1>
  {% if result %}<p class="result">{{ result }}</p>{% endif %}
  <form method="post">
    {% for name, (label, low, high, step) in numeric.items() %}
      <label>{{ label }}
        <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}"
               step="{{ step }}" value="{{ form.get(name, '') }}" required>
      </label>
    {% endfor %}
    {% for name, (label, options) in categorical.items() %}
      <label>{{ label }}
        <select name="{{ name }}">
          {% for text, code in options.items() %}
            <option value="{{ code }}" {% if form.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </label>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  <p><small>For learning purposes only, not medical advice.</small></p>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    status = 200
    if request.method == "POST":
        try:
            values = {name: float(request.form[name]) for name in model.feature_names_in_}
            row = pd.DataFrame([values], columns=model.feature_names_in_)
            prediction = int(model.predict(row)[0])
            result = ("Prediction: likely heart disease" if prediction == 1
                      else "Prediction: unlikely heart disease")
        except (KeyError, ValueError):
            result = "Please fill in every field with a valid number."
            status = 400
    return render_template_string(
        PAGE, numeric=NUMERIC, categorical=CATEGORICAL,
        form=request.form, result=result), status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
