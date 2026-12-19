"""
STUDYWISE AI - Student Burnout Risk Prediction (minimal edition)
One Flask file. Uses the existing Logistic Regression in model.pickle (never retrained).
Put model.pickle in the same folder as this file.
"""
import math
import os
import pickle
import warnings
from collections import OrderedDict

import pandas as pd
from flask import Flask, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = ["model.pickle", "model(1).pickle"]

# ---------------------------------------------------------------------------
# Encodings used when the model was trained (from your Colab notebook)
# ---------------------------------------------------------------------------
FEATURES = ["Major_Category", "Year_of_Study", "Pre_Semester_GPA", "Weekly_GenAI_Hours",
            "Primary_Use_Case", "Prompt_Engineering_Skill", "Paid_Subscription",
            "Traditional_Study_Hours", "Perceived_AI_Dependency", "Institutional_Policy",
            "Skill_Retention_Score"]

CATEGORIES = {
    "Major_Category": OrderedDict([("Arts", 0), ("Business", 1), ("Humanities", 2), ("Medical", 3), ("STEM", 4)]),
    "Year_of_Study": OrderedDict([("Freshman", 0), ("Graduate", 1), ("Junior", 2), ("Senior", 3), ("Sophomore", 4)]),
    "Primary_Use_Case": OrderedDict([("Copywriting/Drafting", 0), ("Debugging/Troubleshooting", 1),
                                     ("Direct Answer Generation", 2), ("Ideation", 3), ("Summarizing Reading", 4)]),
    "Prompt_Engineering_Skill": OrderedDict([("Advanced", 0), ("Beginner", 1), ("Intermediate", 2)]),
    # NOT YET VERIFIED against the notebook. Boolean False=0 / True=1 is assumed.
    # If your notebook shows the opposite, swap the two numbers.
    "Paid_Subscription": OrderedDict([("No", 0), ("Yes", 1)]),
    "Institutional_Policy": OrderedDict([("Actively Encouraged", 0), ("Allowed With Citation", 1), ("Strict Ban", 2)]),
}
CLASS_LABELS = {0: "High", 1: "Low", 2: "Medium"}      # Burnout_Risk_Level codes
SHOW_ORDER = ["Low", "Medium", "High"]

# Observed dataset ranges (inclusive)
NUMERIC = OrderedDict([
    ("Pre_Semester_GPA", (1.183, 3.998)),
    ("Weekly_GenAI_Hours", (0, 40)),
    ("Traditional_Study_Hours", (1, 35.86)),
    ("Perceived_AI_Dependency", (1, 10)),
    ("Skill_Retention_Score", (10.78, 100)),
])
NAMES = {n: n.replace("_", " ").replace("Pre Semester", "Pre-Semester").replace("GenAI", "GenAI") for n in FEATURES}
GROUPS = [("Academic", ["Major_Category", "Year_of_Study", "Pre_Semester_GPA"]),
          ("AI usage", ["Weekly_GenAI_Hours", "Primary_Use_Case", "Prompt_Engineering_Skill", "Paid_Subscription"]),
          ("Study habits", ["Traditional_Study_Hours", "Perceived_AI_Dependency", "Institutional_Policy", "Skill_Retention_Score"])]

# ---------------------------------------------------------------------------
# Load the real model
# ---------------------------------------------------------------------------
MODEL, ERROR, CLASSES = None, None, []
_path = next((os.path.join(BASE_DIR, f) for f in MODEL_FILES if os.path.exists(os.path.join(BASE_DIR, f))), None)
if _path is None:
    ERROR = "model.pickle not found next to app.py."
else:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(_path, "rb") as fh:
                MODEL = pickle.load(fh)
        assert list(MODEL.feature_names_in_) == FEATURES, "feature order mismatch"
        CLASSES = [int(c) for c in MODEL.classes_]
        assert sorted(CLASSES) == sorted(CLASS_LABELS), "unexpected classes"
    except Exception as e:
        MODEL, ERROR = None, "Model could not be loaded: %s" % e

app = Flask(__name__)


def fmt(x):
    x = float(x)
    return str(int(x)) if x == int(x) else ("%.6f" % x).rstrip("0").rstrip(".")


def validate(form):
    vals, errs = {}, {}
    for n in FEATURES:
        raw = (form.get(n) or "").strip()
        if n in CATEGORIES:
            if raw in CATEGORIES[n]:
                vals[n] = raw
            else:
                errs[n] = "Choose an option."
        else:
            lo, hi = NUMERIC[n]
            try:
                v = float(raw)
                if not math.isfinite(v):
                    raise ValueError
            except ValueError:
                errs[n] = "Enter a number."
                continue
            if not lo <= v <= hi:
                errs[n] = "Must be %s to %s." % (fmt(lo), fmt(hi))
            else:
                vals[n] = v
    return vals, errs


def run_model(vals):
    row = [float(CATEGORIES[n][vals[n]]) if n in CATEGORIES else float(vals[n]) for n in FEATURES]
    X = pd.DataFrame([row], columns=FEATURES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = int(MODEL.predict(X)[0])
        proba = MODEL.predict_proba(X)[0]
    return CLASS_LABELS[code], {CLASS_LABELS[c]: float(p) for c, p in zip(CLASSES, proba)}


@app.route("/", methods=["GET", "POST"])
def index():
    vals, errs, result = {}, {}, None
    if request.method == "POST":
        if MODEL is None:
            errs["_"] = ERROR
        else:
            vals, errs = validate(request.form)
            if not errs:
                try:
                    result = run_model(vals)
                except Exception:
                    app.logger.exception("prediction failed")
                    errs["_"] = "Prediction failed. Please check the inputs."
        for n in FEATURES:                       # keep typed text if it was invalid
            if n not in vals and request.form.get(n):
                vals[n] = request.form.get(n)
    return render_template_string(PAGE, vals=vals, errs=errs, result=result, ERROR=ERROR, MODEL=MODEL,
                                  GROUPS=GROUPS, NAMES=NAMES, CATEGORIES=CATEGORIES, NUMERIC=NUMERIC,
                                  SHOW=SHOW_ORDER, fmt=fmt, CLASS_LABELS=CLASS_LABELS, CLASSES=CLASSES)


@app.route("/healthz")
def healthz():
    return ("ok", 200) if MODEL is not None else (ERROR, 503)


PAGE = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>STUDYWISE AI · Student Burnout Risk Prediction</title>
<style>
:root{--deep:#1B3C53;--med:#234C6A;--steel:#456882;--beige:#D2C1B6;--text:#F4EEEA;--muted:#B9C7D2;
--good:#7FC8A0;--mid:#E0BE7C;--bad:#E07A70}
*{box-sizing:border-box}
body{margin:0;font-family:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;color:var(--text);line-height:1.5;
background:radial-gradient(900px 500px at 85% -10%,#2a5878,transparent 60%),#173549;min-height:100vh}
.wrap{max-width:1080px;margin:0 auto;padding:2rem 1.2rem 3rem}
.brand{font-weight:800;letter-spacing:.08em;font-size:.95rem;color:var(--muted)}.brand b{color:var(--beige)}
h1{font-size:clamp(2.6rem,6vw,4.2rem);font-weight:800;letter-spacing:-.025em;line-height:1.05;margin:.6rem 0 .8rem}
h1 span{color:var(--beige)}
.lead{color:var(--muted);max-width:40em;margin:0 0 1.8rem;font-size:1.05rem}
.grid{display:grid;grid-template-columns:1fr 340px;gap:1.2rem;align-items:start}
.card{background:var(--med);border:1px solid rgba(210,193,182,.16);border-radius:16px;padding:1.3rem;box-shadow:0 12px 28px rgba(8,22,33,.3);margin-bottom:1.1rem}
.card h2{font-size:.78rem;text-transform:uppercase;letter-spacing:.12em;color:var(--beige);margin:0 0 .9rem}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:.9rem 1.1rem}
label{display:block;font-weight:600;font-size:.88rem;margin-bottom:.3rem}
select,input{width:100%;background:#173a52;color:var(--text);border:1px solid rgba(210,193,182,.28);border-radius:10px;padding:.62rem .75rem;font:inherit}
select:focus,input:focus{outline:none;border-color:var(--beige);box-shadow:0 0 0 3px rgba(210,193,182,.2)}
option{background:#173a52}
small{display:block;color:var(--muted);font-size:.74rem;margin-top:.2rem}.err{color:#f2b4ad;font-size:.8rem}
.bad input,.bad select{border-color:var(--bad)}
button{width:100%;margin-top:.4rem;background:var(--beige);color:#14303f;border:0;border-radius:12px;padding:.95rem;font:inherit;font-weight:800;font-size:1rem;cursor:pointer;transition:.2s}
button:hover{background:#e3d6cd;transform:translateY(-1px)}
.risk{font-size:2.3rem;font-weight:800;display:flex;align-items:center;gap:.6rem;margin:.1rem 0 1rem}
.dot{width:14px;height:14px;border-radius:50%}
.r-low .dot{background:var(--good)}.r-medium .dot{background:var(--mid)}.r-high .dot{background:var(--bad)}
.row{display:flex;justify-content:space-between;font-size:.9rem;margin:.7rem 0 .3rem}
.bar{height:10px;border-radius:99px;background:rgba(15,38,53,.55);overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px;animation:g 1s ease both}
@keyframes g{from{width:0}}
.f-low{background:var(--good)}.f-medium{background:var(--mid)}.f-high{background:var(--bad)}
dl{margin:0}dl div{display:flex;justify-content:space-between;padding:.4rem 0;border-bottom:1px solid rgba(210,193,182,.12);font-size:.9rem}
dt{color:var(--muted)}dd{margin:0;font-weight:700}
.note{color:var(--muted);font-size:.78rem;margin-top:.8rem}
.alert{background:rgba(224,122,112,.14);border:1px solid rgba(224,122,112,.6);padding:.8rem 1rem;border-radius:12px;margin-bottom:1rem}
.empty{color:var(--muted)}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
@media(max-width:560px){.fields{grid-template-columns:1fr}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head>
<body><div class="wrap">
<div class="brand">STUDYWISE <b>AI</b></div>
<h1>Understand. Predict.<br><span>Improve.</span></h1>
<p class="lead">Predict student burnout risk from academic performance, study habits and generative AI usage, using a trained Logistic Regression model.</p>

{% if ERROR %}<div class="alert">{{ ERROR }}</div>{% endif %}
{% if errs.get('_') %}<div class="alert">{{ errs['_'] }}</div>{% endif %}

<div class="grid">
<form method="post" action="/" novalidate>
  {% for title, names in GROUPS %}
  <div class="card"><h2>{{ title }}</h2><div class="fields">
    {% for n in names %}
    <div class="{{ 'bad' if errs.get(n) }}">
      <label for="{{ n }}">{{ NAMES[n] }}</label>
      {% if n in CATEGORIES %}
        <select id="{{ n }}" name="{{ n }}">
          {% for o in CATEGORIES[n] %}<option {{ 'selected' if vals.get(n) == o }}>{{ o }}</option>{% endfor %}
        </select>
      {% else %}
        {% set lo, hi = NUMERIC[n] %}
        <input id="{{ n }}" name="{{ n }}" type="number" step="any" min="{{ lo }}" max="{{ hi }}" required
               value="{{ fmt(vals[n]) if vals.get(n) is number else vals.get(n, '') }}">
        <small>Range {{ fmt(lo) }} – {{ fmt(hi) }}</small>
      {% endif %}
      {% if errs.get(n) %}<span class="err">{{ errs[n] }}</span>{% endif %}
    </div>
    {% endfor %}
  </div></div>
  {% endfor %}
  <button type="submit" {{ 'disabled' if not MODEL }}>Predict burnout risk</button>
</form>

<aside>
  <div class="card"><h2>Prediction</h2>
  {% if result %}
    <div class="risk r-{{ result[0]|lower }}"><span class="dot"></span>{{ result[0] }} Risk</div>
    {% for lab in SHOW %}
      <div class="row"><span>{{ lab }}</span><b>{{ '%.1f'|format(result[1][lab]*100) }}%</b></div>
      <div class="bar"><i class="f-{{ lab|lower }}" style="width:{{ '%.2f'|format(result[1][lab]*100) }}%"></i></div>
    {% endfor %}
    <p class="note">Probabilities come directly from the model's predict_proba(). This is a statistical estimate, not a diagnosis.</p>
  {% else %}<p class="empty">Fill in the student profile and press Predict.</p>{% endif %}
  </div>
  <div class="card"><h2>Model</h2>
    <dl>
      <div><dt>Algorithm</dt><dd>Logistic Regression</dd></div>
      <div><dt>Input features</dt><dd>11</dd></div>
      <div><dt>Target</dt><dd>Burnout_Risk_Level</dd></div>
      <div><dt>Classes</dt><dd>Low · Medium · High</dd></div>
    </dl>
  </div>
</aside>
</div></div></body></html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
