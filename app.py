import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Only load pickle files you trust: loading one can run code.
with open(Path(__file__).with_name("logistic_model.pkl"), "rb") as f:
    model = pickle.load(f)

# name: (label, minimum, maximum, example)
NUMBERS = {
    "age": ("Age", 18, 100, 45),
    "bmi": ("BMI", 10, 70, 25),
    "waist_to_hip_ratio": ("Waist to hip ratio", 0.5, 1.5, 0.85),
    "systolic_bp": ("Systolic BP", 70, 250, 120),
    "cholesterol_total": ("Total cholesterol", 80, 400, 185),
    "ldl_cholesterol": ("LDL cholesterol", 30, 300, 105),
    "triglycerides": ("Triglycerides", 30, 800, 120),
    "glucose_fasting": ("Fasting glucose", 50, 400, 100),
    "glucose_postprandial": ("Glucose after meal", 50, 500, 150),
    "insulin_level": ("Insulin level", 0, 100, 9),
    "hba1c": ("HbA1c (%)", 3, 18, 6),
    "diabetes_risk_score": ("Diabetes risk score", 0, 100, 30),
}
# The number codes are assumed (alphabetical); check them against your training code.
CHOICES = {
    "education_level": ("Education", ["Graduate", "High school", "No formal", "Postgraduate"]),
    "employment_status": ("Employment", ["Employed", "Retired", "Student", "Unemployed"]),
    "family_history_diabetes": ("Family history of diabetes", ["No", "Yes"]),
    "diabetes_stage": ("Diabetes stage", ["Gestational", "No diabetes", "Pre-diabetes", "Type 1", "Type 2"]),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes Prediction</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; padding: 30px 15px; font-family: "Segoe UI", Arial, sans-serif;
         background: linear-gradient(135deg, #00c9a7, #2575fc, #6a11cb, #f857a6);
         background-size: 300% 300%; animation: flow 14s ease infinite; }
  .card { max-width: 860px; margin: auto; padding: 30px; background: #fff; border-radius: 20px;
          box-shadow: 0 15px 40px rgba(0,0,0,.3); animation: rise .7s ease both; }
  h1 { margin: 0 0 8px; text-align: center; color: #6a11cb; }
  p { text-align: center; color: #666; margin: 0 0 25px; }
  form { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 18px; }
  label { display: block; margin-bottom: 6px; font-weight: 600; color: #2575fc; }
  input, select { width: 100%; padding: 11px; font-size: 15px; border-radius: 10px;
                  border: 2px solid #ddd0fb; background: #faf8ff; transition: .2s; }
  input:focus, select:focus { outline: none; border-color: #f857a6; transform: translateY(-2px); }
  button { grid-column: 1 / -1; padding: 14px; border: 0; border-radius: 12px; cursor: pointer;
           color: #fff; font-size: 18px; font-weight: bold; transition: .2s;
           background: linear-gradient(90deg, #f857a6, #ff5858); }
  button:hover { transform: translateY(-3px); box-shadow: 0 10px 22px rgba(248,87,166,.45); }
  .result { margin-top: 25px; padding: 18px; border-radius: 12px; text-align: center; font-size: 21px;
            font-weight: bold; animation: rise .5s ease both; }
  .yes { background: #ffe0e0; color: #b3202a; }
  .no { background: #d4f8e8; color: #08704f; }
  @keyframes flow { 0%, 100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
  @keyframes rise { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: none; } }
  @media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
  body::before, body::after { content: ""; position: fixed; z-index: -1; width: 260px; height: 260px; border-radius: 50%;
          background: rgba(255,255,255,.22); animation: float 9s ease-in-out infinite alternate; }
  body::before { top: 8%; left: -60px; }
  body::after { bottom: 5%; right: -60px; animation-delay: -4s; }
  h1 { font-size: 34px; background: linear-gradient(90deg, #6a11cb, #f857a6, #00c9a7, #6a11cb); background-size: 300%;
       -webkit-background-clip: text; background-clip: text; color: transparent; animation: flow 6s linear infinite; }
  form > div { padding: 12px; border-radius: 14px; background: #f3f0ff; animation: rise .5s ease both; transition: box-shadow .2s; }
  form > div:nth-child(4n+2) { background: #ffeef6; }
  form > div:nth-child(4n+3) { background: #e8f8ff; }
  form > div:nth-child(4n) { background: #eafbf3; }
  {% for i in range(1, 17) %}form > div:nth-child({{ i }}) { animation-delay: {{ i * 60 }}ms; }{% endfor %}
  form > div:hover { box-shadow: 0 8px 20px rgba(106,17,203,.22); }
  button { background: linear-gradient(90deg, #f857a6, #ff9966, #6a11cb, #f857a6); background-size: 300%;
           animation: flow 5s linear infinite; }
  .result { animation: pop .7s cubic-bezier(.2,1.6,.4,1) both; }
  @keyframes float { to { transform: translate(50px, -60px) scale(1.2); } }
  @keyframes pop { from { opacity: 0; transform: scale(.5); } to { opacity: 1; transform: none; } }
  @media (prefers-reduced-motion: reduce) { *, body::before, body::after { animation: none !important; transition: none !important; } }
</style>
</head>
<body>
<div class="card">
  <h1>Diabetes Prediction</h1>
  <p>Student demo only. This is not medical advice.</p>
  <form method="post" action="#result">
    {% for name, (label, low, high, example) in numbers.items() %}
    <div>
      <label for="{{ name }}">{{ label }}</label>
      <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="any"
             value="{{ form.get(name, example) }}" required>
    </div>
    {% endfor %}
    {% for name, (label, options) in choices.items() %}
    <div>
      <label for="{{ name }}">{{ label }}</label>
      <select id="{{ name }}" name="{{ name }}">
        {% for text in options %}
        <option value="{{ loop.index0 }}" {% if form.get(name) == loop.index0|string %}selected{% endif %}>{{ text }}</option>
        {% endfor %}
      </select>
    </div>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if message %}<div id="result" class="result {{ style }}">{{ message }}</div>{% endif %}
</div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    message, style = None, ""
    if request.method == "POST":
        try:
            data = {}
            for name, (_, low, high, _) in NUMBERS.items():
                data[name] = float(request.form[name])
                if not (math.isfinite(data[name]) and low <= data[name] <= high):
                    raise ValueError
            for name, (_, options) in CHOICES.items():
                data[name] = int(request.form[name])
                if not 0 <= data[name] < len(options):
                    raise ValueError
            row = pd.DataFrame([data])[list(model.feature_names_in_)]
            positive = int(model.predict(row)[0]) == 1
            message = "Model result: diabetes" if positive else "Model result: no diabetes"
            style = "yes" if positive else "no"
        except (KeyError, ValueError):
            message, style = "Please enter valid values in all fields.", "yes"
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES, form=request.form,
                                  message=message, style=style)


if __name__ == "__main__":
    app.run()
