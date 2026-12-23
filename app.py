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
<title>Heart disease risk check</title>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root { color-scheme: light; --bg:#eef4f5; --card:#fff; --ink:#12323b; --muted:#587279;
          --line:#cfdfe2; --accent:#0b6e7a; --on:#fff; --pulse:#d6455d; --good:#1d7a53; }
  @media (prefers-color-scheme: dark) {
    :root { color-scheme: dark; --bg:#0d1d22; --card:#142a31; --ink:#e4f1f2; --muted:#98b3b9;
            --line:#294750; --accent:#4cc3cf; --on:#06232a; --pulse:#ff7a8d; --good:#5fd39f; } }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 Figtree, system-ui, sans-serif; }
  main { max-width:760px; margin:0 auto; padding:2.5rem 1rem; }
  h1 { font-size:2rem; line-height:1.15; margin:0; }
  header p { color:var(--muted); margin:.4rem 0 0; }
  svg { width:100%; height:60px; margin:.75rem 0; fill:none; stroke:var(--pulse); stroke-width:2; }
  section, .result { background:var(--card); border:1px solid var(--line); border-radius:14px;
                     padding:1.25rem; margin-bottom:1rem; }
  h2 { font-size:1.1rem; margin:0 0 1rem; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:1rem; }
  label.field, legend { display:block; font-weight:600; font-size:.92rem; margin-bottom:.35rem; }
  input[type=number] { width:100%; margin-top:.35rem; padding:.65rem .75rem; font:inherit; color:inherit;
                       background:transparent; border:1px solid var(--line); border-radius:8px; }
  fieldset { border:0; margin:0; padding:0; min-width:0; }
  .options { display:flex; flex-wrap:wrap; gap:.4rem; }
  .options label { position:relative; flex:1 1 auto; }
  .options input { position:absolute; opacity:0; }
  .options span { display:block; text-align:center; padding:.55rem .7rem; border:1px solid var(--line);
                  border-radius:8px; cursor:pointer; }
  .options input:checked + span { background:var(--accent); border-color:var(--accent); color:var(--on); }
  input:focus-visible, .options input:focus-visible + span, button:focus-visible {
    outline:3px solid var(--pulse); outline-offset:2px; }
  button { width:100%; padding:.9rem; font:700 1.05rem Figtree, system-ui, sans-serif; cursor:pointer;
           background:var(--accent); color:var(--on); border:0; border-radius:10px; }
  .result { border-left:8px solid var(--good); }
  .result.high, .result.error { border-left-color:var(--pulse); }
  .result strong { display:block; font-size:1.3rem; }
  footer { color:var(--muted); font-size:.85rem; text-align:center; margin-top:1rem; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Heart disease risk check</h1>
    <p>Enter the patient details to get the model's prediction.</p>
    <svg viewBox="0 0 700 60" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 35H150l12-7 12 7h20l8 7 10-38 12 50 9-19h30q18-22 36 0H470l12-7 12 7h20l8 7 10-38 12 50 9-19h147"/>
    </svg>
  </header>

  {% if result %}
  <div class="result {{ level }}" id="result" role="status">
    <strong>{{ result }}</strong>
    {% if level != "error" %}<span>This is a model estimate. A doctor must confirm any diagnosis.</span>{% endif %}
  </div>
  {% endif %}

  <form method="post" action="/#result">
    {% for title, names in sections %}
    <section>
      <h2>{{ title }}</h2>
      <div class="grid">
        {% for name in names %}
          {% if name in numeric %}
            {% set label, low, high, step = numeric[name] %}
            <label class="field">{{ label }}
              <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}"
                     value="{{ form.get(name, '') }}" placeholder="{{ low }} to {{ high }}" required>
            </label>
          {% else %}
            {% set label, options = categorical[name] %}
            <fieldset>
              <legend>{{ label }}</legend>
              <div class="options">
                {% for text, code in options.items() %}
                <label><input type="radio" name="{{ name }}" value="{{ code }}" required
                  {% if form.get(name) == code|string %}checked{% endif %}><span>{{ text }}</span></label>
                {% endfor %}
              </div>
            </fieldset>
          {% endif %}
        {% endfor %}
      </div>
    </section>
    {% endfor %}
    <button type="submit">Get prediction</button>
  </form>
  <footer>For learning purposes only, not medical advice.</footer>
</main>
</body>
</html>
"""

SECTIONS = [
    ("Patient", ["Age", "Gender"]),
    ("Symptoms and vitals", ["ChestPainType", "ExerciseAngina", "RestingBP", "MaxHR"]),
    ("Test results", ["Cholesterol", "FastingBS", "RestingECG", "ST_Slope", "Oldpeak"]),
]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    level = None
    status = 200
    if request.method == "POST":
        try:
            values = {name: float(request.form[name]) for name in model.feature_names_in_}
            row = pd.DataFrame([values], columns=model.feature_names_in_)
            prediction = int(model.predict(row)[0])
            level = "high" if prediction == 1 else "low"
            result = ("Heart disease is likely" if prediction == 1
                      else "Heart disease is unlikely")
        except (KeyError, ValueError):
            result = "Please fill in every field with a valid number."
            level = "error"
            status = 400
    return render_template_string(
        PAGE, numeric=NUMERIC, categorical=CATEGORICAL,
        form=request.form, result=result,
        level=level, sections=SECTIONS), status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
