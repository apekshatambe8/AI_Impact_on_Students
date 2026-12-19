"""
STUDYWISE AI - Student Burnout Risk Prediction
Flask web application around a pre-trained multinomial Logistic Regression model.

The model is loaded from model.pickle and is NEVER retrained or modified.
All encodings below come from the notebook mappings supplied by the project owner.
"""

import csv
import io
import math
import os
import pickle
import threading
import warnings
from collections import OrderedDict
from datetime import datetime

import numpy as np
import pandas as pd
from flask import (Flask, Response, abort, flash, redirect, render_template,
                   request, session, url_for)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# Model file (supports the original upload name too)
# --------------------------------------------------------------------------
MODEL_CANDIDATES = ["model.pickle", "model(1).pickle"]

# --------------------------------------------------------------------------
# EDIT HERE ONLY IF YOUR NOTEBOOK SAYS OTHERWISE
# --------------------------------------------------------------------------
# Feature order the model was trained with (verified against model.feature_names_in_).
FEATURE_ORDER = [
    "Major_Category", "Year_of_Study", "Pre_Semester_GPA", "Weekly_GenAI_Hours",
    "Primary_Use_Case", "Prompt_Engineering_Skill", "Paid_Subscription",
    "Traditional_Study_Hours", "Perceived_AI_Dependency", "Institutional_Policy",
    "Skill_Retention_Score",
]

# Label -> numeric code, exactly as used when the model was trained.
CATEGORIES = {
    "Major_Category": OrderedDict([("Arts", 0), ("Business", 1), ("Humanities", 2),
                                   ("Medical", 3), ("STEM", 4)]),
    "Year_of_Study": OrderedDict([("Freshman", 0), ("Graduate", 1), ("Junior", 2),
                                  ("Senior", 3), ("Sophomore", 4)]),
    "Primary_Use_Case": OrderedDict([("Copywriting/Drafting", 0),
                                     ("Debugging/Troubleshooting", 1),
                                     ("Direct Answer Generation", 2),
                                     ("Ideation", 3), ("Summarizing Reading", 4)]),
    "Prompt_Engineering_Skill": OrderedDict([("Advanced", 0), ("Beginner", 1),
                                             ("Intermediate", 2)]),
    # The notebook stored this column as Boolean and the encoded data holds 0/1.
    # Any standard Boolean encoding gives False = 0 and True = 1.
    # If your notebook shows the opposite, swap the two numbers below.
    "Paid_Subscription": OrderedDict([("No", 0), ("Yes", 1)]),
    "Institutional_Policy": OrderedDict([("Actively Encouraged", 0),
                                         ("Allowed With Citation", 1),
                                         ("Strict Ban", 2)]),
}

# Target classes: model class code -> label (from the notebook).
CLASS_LABELS = {0: "High", 1: "Low", 2: "Medium"}
CLASS_DISPLAY_ORDER = [1, 2, 0]          # Low, Medium, High

# Observed dataset ranges (inclusive) used as input boundaries.
NUMERIC = OrderedDict([
    ("Pre_Semester_GPA", dict(min=1.183, max=3.998, step=0.001, default=3.0)),
    ("Weekly_GenAI_Hours", dict(min=0, max=40, step=0.1, default=10)),
    ("Traditional_Study_Hours", dict(min=1, max=35.86, step=0.01, default=15)),
    ("Perceived_AI_Dependency", dict(min=1, max=10, step=0.1, default=5)),
    ("Skill_Retention_Score", dict(min=10.78, max=100, step=0.01, default=60)),
])

LABELS = {
    "Major_Category": "Major Category",
    "Year_of_Study": "Year of Study",
    "Pre_Semester_GPA": "Pre-Semester GPA",
    "Weekly_GenAI_Hours": "Weekly GenAI Hours",
    "Primary_Use_Case": "Primary Use Case",
    "Prompt_Engineering_Skill": "Prompt Engineering Skill",
    "Paid_Subscription": "Paid Subscription",
    "Traditional_Study_Hours": "Traditional Study Hours",
    "Perceived_AI_Dependency": "Perceived AI Dependency",
    "Institutional_Policy": "Institutional Policy",
    "Skill_Retention_Score": "Skill Retention Score",
}

HELP = {
    "Major_Category": "Broad field of the student's degree.",
    "Year_of_Study": "Current stage of study.",
    "Pre_Semester_GPA": "Grade point average before the semester began.",
    "Weekly_GenAI_Hours": "Hours per week spent using generative AI tools.",
    "Primary_Use_Case": "Main way generative AI is used for studies.",
    "Prompt_Engineering_Skill": "Self-assessed skill at writing effective AI prompts.",
    "Paid_Subscription": "Whether the student pays for a generative AI subscription.",
    "Traditional_Study_Hours": "Hours per week of study without AI tools.",
    "Perceived_AI_Dependency": "How dependent the student feels on AI (1 = low, 10 = high).",
    "Institutional_Policy": "The institution's policy on generative AI use.",
    "Skill_Retention_Score": "Score describing how well skills are retained.",
}

SECTIONS = [
    ("Academic Information", ["Major_Category", "Year_of_Study", "Pre_Semester_GPA"]),
    ("AI Usage & Skills", ["Weekly_GenAI_Hours", "Primary_Use_Case",
                           "Prompt_Engineering_Skill", "Paid_Subscription"]),
    ("Study Habits & Environment", ["Traditional_Study_Hours", "Perceived_AI_Dependency",
                                    "Institutional_Policy", "Skill_Retention_Score"]),
]

# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
MODEL = None
MODEL_ERROR = None
CLASS_ORDER = []          # model.classes_ as plain ints


def load_model():
    global MODEL, MODEL_ERROR, CLASS_ORDER
    path = next((os.path.join(BASE_DIR, n) for n in MODEL_CANDIDATES
                 if os.path.exists(os.path.join(BASE_DIR, n))), None)
    if path is None:
        MODEL_ERROR = "Model file not found. Place model.pickle next to app.py."
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(path, "rb") as fh:
                model = pickle.load(fh)
        if not (hasattr(model, "predict") and hasattr(model, "predict_proba")):
            raise ValueError("The pickle does not contain a classifier with predict_proba().")
        names = list(getattr(model, "feature_names_in_", FEATURE_ORDER))
        if names != FEATURE_ORDER:
            raise ValueError("Feature order in the model differs from FEATURE_ORDER: %s" % names)
        classes = [int(c) for c in model.classes_]
        if sorted(classes) != sorted(CLASS_LABELS):
            raise ValueError("Unexpected model classes: %s" % classes)
        MODEL, CLASS_ORDER = model, classes
    except Exception as exc:                      # keep the site alive, show a message
        MODEL_ERROR = "Model could not be loaded: %s" % exc


load_model()

# --------------------------------------------------------------------------
# Flask app + in-memory, per-visitor history
# --------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(24)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

HISTORY = OrderedDict()           # sid -> {"next": int, "items": [records]}
HISTORY_LOCK = threading.Lock()
MAX_PER_SESSION, MAX_SESSIONS = 100, 500


def sid():
    if "sid" not in session:
        session["sid"] = os.urandom(8).hex()
    return session["sid"]


def user_history():
    key = sid()
    with HISTORY_LOCK:
        if key not in HISTORY:
            HISTORY[key] = {"next": 1, "items": []}
            while len(HISTORY) > MAX_SESSIONS:
                HISTORY.popitem(last=False)
        HISTORY.move_to_end(key)
        return HISTORY[key]


# --------------------------------------------------------------------------
# Validation + prediction
# --------------------------------------------------------------------------
def parse_profile(form, prefix=""):
    """Returns (values, errors). values holds display values (text / float)."""
    values, errors = {}, {}
    for name in FEATURE_ORDER:
        raw = (form.get(prefix + name) or "").strip()
        if name in CATEGORIES:
            if raw not in CATEGORIES[name]:
                errors[name] = "Please choose a valid option."
            else:
                values[name] = raw
        else:
            spec = NUMERIC[name]
            try:
                num = float(raw)
                if not math.isfinite(num):
                    raise ValueError
            except ValueError:
                errors[name] = "Enter a number."
                continue
            if num < spec["min"] or num > spec["max"]:
                errors[name] = "Must be between %s and %s." % (fmt(spec["min"]), fmt(spec["max"]))
            else:
                values[name] = num
    return values, errors


def predict(values):
    """Runs the real model. Returns (label, {label: probability}) with correct class mapping."""
    row = []
    for name in FEATURE_ORDER:
        row.append(float(CATEGORIES[name][values[name]]) if name in CATEGORIES
                   else float(values[name]))
    frame = pd.DataFrame([row], columns=FEATURE_ORDER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = int(MODEL.predict(frame)[0])
        proba = MODEL.predict_proba(frame)[0]
    probs = {CLASS_LABELS[c]: float(p) for c, p in zip(CLASS_ORDER, proba)}
    return CLASS_LABELS[code], probs


def fmt(x):
    """Number as typed: no rounding beyond float representation."""
    x = float(x)
    return str(int(x)) if x == int(x) else ("%.6f" % x).rstrip("0").rstrip(".")


def display(name, value):
    return fmt(value) if name in NUMERIC else str(value)


def make_record(values):
    label, probs = predict(values)
    hist = user_history()
    with HISTORY_LOCK:
        rec = {"id": hist["next"], "time": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
               "inputs": dict(values), "risk": label, "probs": probs}
        hist["next"] += 1
        hist["items"].append(rec)
        del hist["items"][:-MAX_PER_SESSION]
    return rec


def find_record(rid):
    for rec in user_history()["items"]:
        if rec["id"] == rid:
            return rec
    return None


def defaults():
    out = {}
    for name in FEATURE_ORDER:
        out[name] = (next(iter(CATEGORIES[name])) if name in CATEGORIES
                     else NUMERIC[name]["default"])
    return out


@app.context_processor
def inject():
    return dict(
        fmt=fmt, display=display, LABELS=LABELS, HELP=HELP, SECTIONS=SECTIONS,
        CATEGORIES=CATEGORIES, NUMERIC=NUMERIC, CLASS_DISPLAY=[CLASS_LABELS[c] for c in CLASS_DISPLAY_ORDER],
        model_error=MODEL_ERROR, history_count=len(user_history()["items"]),
        FEATURE_ORDER=FEATURE_ORDER, endpoint=request.endpoint,
    )


@app.after_request
def headers(resp):
    if request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "public, max-age=86400"
    else:
        resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html", layout="top")


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    values, errors = defaults(), {}
    if request.method == "POST":
        if MODEL is None:
            flash(MODEL_ERROR, "error")
        else:
            parsed, errors = parse_profile(request.form)
            values.update(parsed)
            for k in errors:               # keep what the user typed for fields with errors
                if k in NUMERIC and request.form.get(k):
                    values[k] = request.form.get(k)
            if not errors:
                try:
                    rec = make_record(values)
                    return redirect(url_for("result_page", rid=rec["id"]))
                except Exception:
                    app.logger.exception("prediction failed")
                    flash("The prediction could not be completed. Please check your inputs and try again.", "error")
            else:
                flash("Please correct the highlighted fields.", "error")
    else:
        rid = request.args.get("from", type=int)
        rec = find_record(rid) if rid else None
        if rec:
            values.update(rec["inputs"])
    return render_template("predict.html", layout="side", values=values, errors=errors)


@app.route("/result/<int:rid>")
def result_page(rid):
    rec = find_record(rid)
    if rec is None:
        flash("That prediction is no longer available (history lives only in this session).", "error")
        return redirect(url_for("predict_page"))
    return render_template("result.html", layout="side", rec=rec)


def report_text(rec):
    lines = ["STUDYWISE AI - Student Burnout Risk Report",
             "=" * 44,
             "Generated : %s" % rec["time"],
             "Prediction: %s Risk" % rec["risk"],
             "",
             "Probability breakdown (from the Logistic Regression model)"]
    for c in CLASS_DISPLAY_ORDER:
        lab = CLASS_LABELS[c]
        lines.append("  %-7s %6.2f%%" % (lab, rec["probs"][lab] * 100))
    lines += ["", "Submitted inputs"]
    for name in FEATURE_ORDER:
        lines.append("  %-26s %s" % (LABELS[name], display(name, rec["inputs"][name])))
    lines += ["", "Note: This is a statistical estimate from a machine-learning model.",
              "It is not a medical diagnosis and is not clinically validated."]
    return "\n".join(lines) + "\n"


@app.route("/report/<int:rid>.txt")
def report(rid):
    rec = find_record(rid)
    if rec is None:
        abort(404)
    return Response(report_text(rec), mimetype="text/plain; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=studywise_report_%d.txt" % rid})


@app.route("/history")
def history_page():
    items = list(reversed(user_history()["items"]))
    selected = find_record(request.args.get("view", type=int) or -1)
    return render_template("history.html", layout="side", items=items, selected=selected)


@app.route("/history/clear", methods=["POST"])
def history_clear():
    hist = user_history()
    with HISTORY_LOCK:
        hist["items"].clear()
    flash("History cleared.", "success")
    return redirect(url_for("history_page"))


@app.route("/history.csv")
def history_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Prediction", "Time", "Predicted risk", "Low %", "Medium %", "High %"]
                    + [LABELS[n] for n in FEATURE_ORDER])
    for rec in user_history()["items"]:
        writer.writerow([rec["id"], rec["time"], rec["risk"]]
                        + ["%.2f" % (rec["probs"][l] * 100) for l in ("Low", "Medium", "High")]
                        + [display(n, rec["inputs"][n]) for n in FEATURE_ORDER])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=studywise_history.csv"})


@app.route("/compare", methods=["GET", "POST"])
def compare_page():
    a_vals, b_vals = defaults(), defaults()
    a_err = b_err = {}
    result = None
    if request.method == "POST":
        if MODEL is None:
            flash(MODEL_ERROR, "error")
        else:
            pa, a_err = parse_profile(request.form, "a_")
            pb, b_err = parse_profile(request.form, "b_")
            a_vals.update(pa)
            b_vals.update(pb)
            if a_err or b_err:
                flash("Please correct the highlighted fields.", "error")
            else:
                try:
                    la, pra = predict(a_vals)
                    lb, prb = predict(b_vals)
                    diffs = [n for n in FEATURE_ORDER if a_vals[n] != b_vals[n]]
                    result = dict(a=dict(risk=la, probs=pra), b=dict(risk=lb, probs=prb), diffs=diffs)
                except Exception:
                    app.logger.exception("comparison failed")
                    flash("The comparison could not be completed.", "error")
    return render_template("compare.html", layout="side", a=a_vals, b=b_vals,
                           a_err=a_err, b_err=b_err, result=result)


@app.route("/about")
def about_page():
    info = None
    if MODEL is not None:
        info = dict(type=type(MODEL).__name__, features=len(FEATURE_ORDER),
                    classes=", ".join("%d = %s" % (c, CLASS_LABELS[c]) for c in CLASS_ORDER))
    return render_template("about.html", layout="side", info=info)


@app.route("/healthz")
def healthz():
    return ("ok", 200) if MODEL is not None else (MODEL_ERROR, 503)


@app.errorhandler(404)
def not_found(_e):
    return render_template("home.html", layout="top"), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
