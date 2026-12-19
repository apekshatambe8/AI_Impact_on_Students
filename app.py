"""
STUDYWISE AI - Student Burnout Risk Prediction
Flask web application around a pre-trained multinomial Logistic Regression model.

The model is loaded from model.pickle and is NEVER retrained or modified.
All encodings below come from the notebook mappings supplied by the project owner.
"""

import csv
import io
import logging
import math
import os
import pickle
import threading
import warnings
from collections import OrderedDict
from datetime import datetime

import numpy as np
import pandas as pd
from jinja2 import DictLoader
from flask import (Flask, Response, abort, flash, redirect, render_template,
                   request, session, url_for)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# EMBEDDED PAGES AND ASSETS
# Everything the website needs (HTML templates, CSS, JavaScript, SVG images) is
# stored inside this file, so Render only needs app.py, requirements.txt and
# model.pickle. This section is generated; edit text inside the strings if needed.
# --------------------------------------------------------------------------
EMBEDDED_TEMPLATES = {'_fields.html': '{# Renders the 11 inputs. prefix lets the compare page use two copies. #}\n{% macro field(name, prefix, values, errors) %}\n  {% set id = prefix ~ name %}\n  <div class="field {{ \'has-error\' if errors.get(name) }}">\n    <label for="{{ id }}">{{ LABELS[name] }}<span class="tip" tabindex="0" data-tip="{{ HELP[name] }}">?</span></label>\n    {% if name in CATEGORIES %}\n      <select id="{{ id }}" name="{{ id }}" required>\n        {% for opt in CATEGORIES[name] %}<option value="{{ opt }}" {{ \'selected\' if values[name] == opt }}>{{ opt }}</option>{% endfor %}\n      </select>\n    {% else %}\n      {% set s = NUMERIC[name] %}\n      <div class="num-row">\n        <input type="range" class="rng" min="{{ s.min }}" max="{{ s.max }}" step="{{ s.step }}" value="{{ values[name] }}" data-for="{{ id }}" aria-label="{{ LABELS[name] }} slider">\n        <input type="number" id="{{ id }}" name="{{ id }}" min="{{ s.min }}" max="{{ s.max }}" step="any" value="{{ fmt(values[name]) if values[name] is number else values[name] }}" required inputmode="decimal">\n      </div>\n      <small class="range-note">Dataset range: {{ fmt(s.min) }} – {{ fmt(s.max) }}{{ \' \' ~ s.unit if s.unit }}</small>\n    {% endif %}\n    {% if errors.get(name) %}<small class="err">{{ errors[name] }}</small>{% endif %}\n  </div>\n{% endmacro %}\n', 'about.html': '{% extends "base.html" %}\n{% block title %}About Model{% endblock %}\n{% block content %}\n<div class="page-head reveal">\n  <div><h1 class="page-title">About the Model</h1>\n  <p class="muted">What STUDYWISE AI predicts and how the prediction is produced.</p></div>\n  <img class="head-art float" src="{{ url_for(\'static\', filename=\'images/assistant.svg\') }}" alt="" width="120" height="120">\n</div>\n\n<section class="card reveal">\n  <h3>Workflow</h3>\n  <div class="flow">\n    <div class="node"><b>1</b>Student Information</div><span class="arrow">→</span>\n    <div class="node"><b>2</b>Data Preprocessing</div><span class="arrow">→</span>\n    <div class="node"><b>3</b>Logistic Regression</div><span class="arrow">→</span>\n    <div class="node hl"><b>4</b>Burnout Risk Prediction</div>\n  </div>\n  <p class="muted small">Categorical answers are converted to the same numeric codes used during training and fed to the model in the original 11-feature order.</p>\n</section>\n\n<div class="two-col">\n  <section class="card reveal">\n    <h3>What is Logistic Regression?</h3>\n    <p>Logistic Regression is a classic supervised machine-learning algorithm: it learns from labelled examples and is then used to classify new ones. It combines the input features with learned weights and converts the result into probabilities. Here it is multinomial: it produces one probability for each of the three risk levels, and the class with the highest probability is the prediction.</p>\n    <p>It is a good fit for a portfolio project because it is fast, transparent and its probabilities add up to 100%.</p>\n  </section>\n  <section class="card reveal">\n    <h3>What does it predict?</h3>\n    <p><b>Burnout_Risk_Level</b> has three classes: <span class="chip chip-low"><i class="status"></i>Low</span> <span class="chip chip-medium"><i class="status"></i>Medium</span> <span class="chip chip-high"><i class="status"></i>High</span></p>\n    <p>The training dataset had 50,000 records and 11 input features.</p>\n    {% if info %}\n    <dl class="kv-list">\n      <div><dt>Model type</dt><dd>{{ info.type }}</dd></div>\n      <div><dt>Features</dt><dd>{{ info.features }}</dd></div>\n      <div><dt>Class codes</dt><dd>{{ info.classes }}</dd></div>\n    </dl>\n    {% endif %}\n  </section>\n</div>\n\n<section class="card reveal">\n  <h3>The 11 input features</h3>\n  <div class="feat-grid">\n    {% for title, names in SECTIONS %}\n    <div><h4>{{ title }}</h4>\n      <ul>{% for n in names %}<li><b>{{ LABELS[n] }}</b><span>{{ HELP[n] }}</span></li>{% endfor %}</ul></div>\n    {% endfor %}\n  </div>\n</section>\n\n<section class="card reveal">\n  <h3>Limitations &amp; responsible use</h3>\n  <ul class="plain">\n    <li>This tool estimates a statistical risk level. It does not diagnose burnout and has not been clinically validated.</li>\n    <li>No accuracy or other performance metric is shown because none is stored with the model.</li>\n    <li>Differences between profiles describe model output only and do not prove cause and effect.</li>\n    <li>If you are struggling, please speak to a counsellor, doctor or someone you trust.</li>\n  </ul>\n</section>\n{% endblock %}\n', 'base.html': '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <meta name="viewport" content="width=device-width, initial-scale=1">\n  <title>{% block title %}STUDYWISE AI{% endblock %} · Student Burnout Risk Prediction</title>\n  <meta name="description" content="STUDYWISE AI predicts student burnout risk from academic performance, study habits and generative AI usage patterns.">\n  <meta name="theme-color" content="#1B3C53">\n  <link rel="icon" type="image/svg+xml" href="{{ url_for(\'static\', filename=\'images/logo.svg\') }}">\n  <link rel="stylesheet" href="{{ url_for(\'static\', filename=\'css/style.css\') }}">\n</head>\n<body class="layout-{{ layout }}">\n<div class="bg-glow" aria-hidden="true">\n  <span class="orb o1"></span><span class="orb o2"></span>\n  {% for i in range(14) %}<i class="dot d{{ i }}"></i>{% endfor %}\n</div>\n\n{% macro icon(name) -%}\n  {%- if name == \'home\' -%}<svg viewBox="0 0 24 24"><path d="M3 11.5 12 4l9 7.5M5.5 10v9.5h13V10"/></svg>\n  {%- elif name == \'predict\' -%}<svg viewBox="0 0 24 24"><path d="M4 19V5m0 14h16M8 15l3-4 3 2 5-6"/></svg>\n  {%- elif name == \'history\' -%}<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/></svg>\n  {%- elif name == \'compare\' -%}<svg viewBox="0 0 24 24"><path d="M8 4v16M16 4v16M4 8h8M12 16h8"/></svg>\n  {%- elif name == \'about\' -%}<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5M12 7.6v.2"/></svg>\n  {%- endif -%}\n{%- endmacro %}\n\n{% set nav = [(\'home\',\'Home\',\'home\'),(\'predict_page\',\'New Prediction\',\'predict\'),(\'history_page\',\'History\',\'history\'),(\'compare_page\',\'Compare\',\'compare\'),(\'about_page\',\'About Model\',\'about\')] %}\n\n{% if layout == \'top\' %}\n<header class="topbar">\n  <a class="brand" href="{{ url_for(\'home\') }}"><img src="{{ url_for(\'static\', filename=\'images/logo.svg\') }}" alt="" width="38" height="38"><span>STUDYWISE <b>AI</b></span></a>\n  <button class="menu-btn" type="button" aria-label="Menu" aria-expanded="false" data-menu><span></span><span></span><span></span></button>\n  <nav class="topnav" id="mainnav">\n    {% for ep, label, ic in nav %}<a href="{{ url_for(ep) }}" class="{{ \'active\' if endpoint == ep }}">{{ label }}</a>{% endfor %}\n  </nav>\n</header>\n{% else %}\n<aside class="sidebar">\n  <div class="side-head">\n    <a class="brand" href="{{ url_for(\'home\') }}"><img src="{{ url_for(\'static\', filename=\'images/logo.svg\') }}" alt="" width="38" height="38"><span>STUDYWISE <b>AI</b></span></a>\n    <button class="menu-btn" type="button" aria-label="Menu" aria-expanded="false" data-menu><span></span><span></span><span></span></button>\n  </div>\n  <nav class="sidenav" id="mainnav">\n    {% for ep, label, ic in nav %}\n    <a href="{{ url_for(ep) }}" class="{{ \'active\' if endpoint == ep or (ep == \'predict_page\' and endpoint == \'result_page\') }}">\n      {{ icon(ic) }}<span>{{ label }}</span>\n      {% if ep == \'history_page\' and history_count %}<em class="badge">{{ history_count }}</em>{% endif %}\n    </a>\n    {% endfor %}\n  </nav>\n  <div class="side-foot">\n    <img class="side-art" src="{{ url_for(\'static\', filename=\'images/assistant.svg\') }}" alt="" width="120" height="120">\n    <p>Predictions come from a trained Logistic Regression model. Not a medical diagnosis.</p>\n  </div>\n</aside>\n{% endif %}\n\n<main class="main">\n  {% if model_error %}<div class="flash error">{{ model_error }}</div>{% endif %}\n  {% with msgs = get_flashed_messages(with_categories=true) %}\n    {% for cat, msg in msgs %}<div class="flash {{ cat }}" role="status">{{ msg }}</div>{% endfor %}\n  {% endwith %}\n  {% block content %}{% endblock %}\n</main>\n\n<div class="loader" id="loader" hidden>\n  <div class="loader-box"><div class="spinner"></div><p>Analysing student profile…</p></div>\n</div>\n<script src="{{ url_for(\'static\', filename=\'js/app.js\') }}"></script>\n{% block scripts %}{% endblock %}\n</body>\n</html>\n', 'compare.html': '{% extends "base.html" %}\n{% from "_fields.html" import field with context %}\n{% block title %}Compare Profiles{% endblock %}\n{% block content %}\n<div class="page-head reveal">\n  <div><h1 class="page-title">Compare Profiles</h1>\n  <p class="muted">Predict two student profiles with the same model and see how the results differ. Differences describe model output only, not causes.</p></div>\n  <img class="head-art float" src="{{ url_for(\'static\', filename=\'images/assistant.svg\') }}" alt="" width="110" height="110">\n</div>\n\n{% if result %}\n<section class="compare-results reveal" id="results">\n  {% for key, title, r in [(\'a\',\'Profile A\',result.a),(\'b\',\'Profile B\',result.b)] %}\n  <article class="card cmp">\n    <span class="eyebrow">{{ title }}</span>\n    <div class="risk risk-{{ r.risk|lower }} sm"><i class="status"></i>{{ r.risk }} Risk</div>\n    {% for lab in CLASS_DISPLAY %}\n    <div class="bar-row">\n      <div class="bar-label"><span><i class="status s-{{ lab|lower }}"></i>{{ lab }}</span><b>{{ \'%.1f\'|format(r.probs[lab]*100) }}%</b></div>\n      <div class="bar"><span class="fill f-{{ lab|lower }}" style="--w:{{ \'%.2f\'|format(r.probs[lab]*100) }}%"></span></div>\n    </div>\n    {% endfor %}\n  </article>\n  {% endfor %}\n</section>\n\n<section class="card reveal">\n  <h3>Probability comparison</h3>\n  <div class="table-scroll"><table class="tbl">\n    <thead><tr><th>Class</th><th>Profile A</th><th>Profile B</th><th>Difference (B − A)</th></tr></thead>\n    <tbody>\n    {% for lab in CLASS_DISPLAY %}\n      {% set d = (result.b.probs[lab] - result.a.probs[lab]) * 100 %}\n      <tr><td>{{ lab }} Risk</td><td>{{ \'%.1f\'|format(result.a.probs[lab]*100) }}%</td><td>{{ \'%.1f\'|format(result.b.probs[lab]*100) }}%</td>\n      <td>{{ \'%+.1f\'|format(d) }} pts</td></tr>\n    {% endfor %}\n    </tbody></table></div>\n</section>\n\n<section class="card reveal">\n  <h3>Input differences</h3>\n  {% if result.diffs %}\n  <div class="table-scroll"><table class="tbl">\n    <thead><tr><th>Feature</th><th>Profile A</th><th>Profile B</th></tr></thead>\n    <tbody>{% for n in result.diffs %}<tr><td>{{ LABELS[n] }}</td><td>{{ display(n, a[n]) }}</td><td>{{ display(n, b[n]) }}</td></tr>{% endfor %}</tbody>\n  </table></div>\n  {% else %}<p class="muted">The two profiles are identical, so the predictions are identical.</p>{% endif %}\n</section>\n{% endif %}\n\n<form method="post" action="{{ url_for(\'compare_page\') }}#results" id="cform" class="reveal">\n  <div class="compare-forms">\n    {% for pre, title, vals, errs in [(\'a_\',\'Profile A\',a,a_err),(\'b_\',\'Profile B\',b,b_err)] %}\n    <section class="card form-card">\n      <h2><span class="num">{{ pre[0]|upper }}</span>{{ title }}</h2>\n      <div class="fields one">\n        {% for sec, names in SECTIONS %}{% for n in names %}{{ field(n, pre, vals, errs) }}{% endfor %}{% endfor %}\n      </div>\n    </section>\n    {% endfor %}\n  </div>\n  <div class="btn-row">\n    <a class="btn ghost" href="{{ url_for(\'compare_page\') }}">Reset</a>\n    <button type="submit" class="btn primary" {{ \'disabled\' if model_error }}>Compare Profiles</button>\n  </div>\n</form>\n{% endblock %}\n', 'history.html': '{% extends "base.html" %}\n{% block title %}History{% endblock %}\n{% block content %}\n<div class="page-head reveal">\n  <div><h1 class="page-title">Prediction History</h1>\n  <p class="muted">Stored in this browser session on the server. It may disappear when the server restarts or your session ends.</p></div>\n  <img class="head-art float" src="{{ url_for(\'static\', filename=\'images/wellbeing.svg\') }}" alt="" width="120" height="105">\n</div>\n\n{% if items %}\n<div class="toolbar reveal">\n  <a class="btn ghost" href="{{ url_for(\'history_csv\') }}">Download CSV</a>\n  <button class="btn danger" type="button" data-open="confirmClear">Clear History</button>\n</div>\n<section class="card table-card reveal">\n  <div class="table-scroll">\n  <table class="tbl">\n    <thead><tr><th>#</th><th>Date &amp; time</th><th>Predicted risk</th><th>Low</th><th>Medium</th><th>High</th><th></th></tr></thead>\n    <tbody>\n    {% for r in items %}\n      <tr class="{{ \'sel\' if selected and selected.id == r.id }}">\n        <td>{{ r.id }}</td><td>{{ r.time }}</td>\n        <td><span class="chip chip-{{ r.risk|lower }}"><i class="status"></i>{{ r.risk }}</span></td>\n        <td>{{ \'%.1f\'|format(r.probs[\'Low\']*100) }}%</td>\n        <td>{{ \'%.1f\'|format(r.probs[\'Medium\']*100) }}%</td>\n        <td>{{ \'%.1f\'|format(r.probs[\'High\']*100) }}%</td>\n        <td><a class="link" href="{{ url_for(\'history_page\', view=r.id) }}#details">View details</a></td>\n      </tr>\n    {% endfor %}\n    </tbody>\n  </table>\n  </div>\n</section>\n\n{% if selected %}\n<section class="card reveal" id="details">\n  <h3>Prediction #{{ selected.id }} · {{ selected.risk }} Risk</h3>\n  <p class="muted small">{{ selected.time }}</p>\n  <dl class="review cols">\n    {% for n in FEATURE_ORDER %}<div><dt>{{ LABELS[n] }}</dt><dd>{{ display(n, selected.inputs[n]) }}</dd></div>{% endfor %}\n  </dl>\n  <div class="btn-row left">\n    <a class="btn ghost" href="{{ url_for(\'predict_page\', **{\'from\': selected.id}) }}">Reuse these inputs</a>\n    <a class="btn ghost" href="{{ url_for(\'result_page\', rid=selected.id) }}">Open result</a>\n    <a class="btn ghost" href="{{ url_for(\'report\', rid=selected.id) }}">Download Report</a>\n  </div>\n</section>\n{% endif %}\n\n<div class="modal" id="confirmClear" hidden>\n  <div class="modal-box">\n    <h3>Clear all history?</h3>\n    <p class="muted">This removes all {{ items|length }} predictions from this session. It cannot be undone.</p>\n    <form method="post" action="{{ url_for(\'history_clear\') }}" class="btn-row">\n      <button type="button" class="btn ghost" data-close>Cancel</button>\n      <button type="submit" class="btn danger">Yes, clear</button>\n    </form>\n  </div>\n</div>\n{% else %}\n<section class="card empty reveal">\n  <img class="float" src="{{ url_for(\'static\', filename=\'images/wellbeing.svg\') }}" alt="" width="170" height="150">\n  <h3>No predictions yet</h3>\n  <p class="muted">Run a prediction and it will appear here.</p>\n  <a class="btn primary" href="{{ url_for(\'predict_page\') }}">Start New Prediction</a>\n</section>\n{% endif %}\n{% endblock %}\n', 'home.html': '{% extends "base.html" %}\n{% block title %}Understand the Impact of AI on Students{% endblock %}\n{% block content %}\n<section class="hero">\n  <div class="hero-text reveal">\n    <span class="pill"><span class="pulse"></span>AI-powered insights</span>\n    <h1>Understand the Impact of <span class="accent">AI on Students</span></h1>\n    <p class="lead">STUDYWISE AI uses a trained Logistic Regression model to estimate student burnout risk from academic performance, study habits and generative AI usage.</p>\n    <div class="hero-actions">\n      <a class="btn primary big" href="{{ url_for(\'predict_page\') }}">Start Prediction <span aria-hidden="true">→</span></a>\n      <a class="btn ghost big" href="{{ url_for(\'about_page\') }}">About the model</a>\n    </div>\n  </div>\n  <div class="hero-art reveal" style="--d:.15s">\n    <img class="float" src="{{ url_for(\'static\', filename=\'images/hero.svg\') }}" alt="Illustration of a student studying with a laptop showing AI analytics" width="680" height="520">\n  </div>\n</section>\n\n<section class="feature-row">\n  <article class="card feature reveal" style="--d:.05s">\n    <div class="f-ico"><svg viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h10"/></svg></div>\n    <div><h3>11 Input Features</h3><p>Academic, AI-usage and study-habit factors</p></div>\n  </article>\n  <article class="card feature reveal" style="--d:.12s">\n    <div class="f-ico"><svg viewBox="0 0 24 24"><path d="M4 19c4 0 4-14 8-14s4 14 8 14"/></svg></div>\n    <div><h3>Logistic Regression</h3><p>Trained machine-learning classifier</p></div>\n  </article>\n  <article class="card feature reveal" style="--d:.19s">\n    <div class="f-ico"><svg viewBox="0 0 24 24"><path d="M5 19v-5M12 19V8M19 19V4"/></svg></div>\n    <div><h3>3 Burnout Risk Levels</h3><p>Low, Medium and High with probabilities</p></div>\n  </article>\n</section>\n\n<section class="card model-card reveal">\n  <h2>About This Model</h2>\n  <dl class="kv-grid">\n    <div><dt>Model Type</dt><dd>Logistic Regression</dd></div>\n    <div><dt>Features Used</dt><dd>11</dd></div>\n    <div><dt>Target Variable</dt><dd>Burnout_Risk_Level</dd></div>\n    <div><dt>Risk Levels</dt><dd>Low, Medium, High</dd></div>\n  </dl>\n</section>\n<footer class="foot">STUDYWISE AI is an educational machine-learning project. Results are statistical estimates, not a diagnosis.</footer>\n{% endblock %}\n', 'predict.html': '{% extends "base.html" %}\n{% from "_fields.html" import field with context %}\n{% block title %}New Prediction{% endblock %}\n{% block content %}\n<div class="page-head reveal">\n  <div>\n    <h1 class="page-title">New Prediction</h1>\n    <p class="muted">Enter the student profile. The trained model estimates burnout risk and shows all three probabilities.</p>\n  </div>\n</div>\n\n<ol class="steps reveal" id="steps">\n  <li class="on" data-step="1"><span>1</span>Student Information</li>\n  <li data-step="2"><span>2</span>Review &amp; Predict</li>\n</ol>\n\n<form method="post" action="{{ url_for(\'predict_page\') }}" id="pform" novalidate class="form-grid">\n  <div class="form-main">\n    <div id="step1">\n      {% for title, names in SECTIONS %}\n      <section class="card form-card reveal" style="--d:{{ loop.index0 * 0.08 }}s">\n        <h2><span class="num">{{ loop.index }}</span>{{ title }}</h2>\n        <div class="fields">\n          {% for n in names %}{{ field(n, \'\', values, errors) }}{% endfor %}\n        </div>\n      </section>\n      {% endfor %}\n      <div class="btn-row">\n        <button type="button" class="btn ghost" id="resetBtn">Reset</button>\n        <button type="button" class="btn primary" id="nextBtn">Next <span aria-hidden="true">→</span></button>\n      </div>\n    </div>\n\n    <div id="step2" hidden>\n      <section class="card form-card">\n        <h2><span class="num">✓</span>Review your inputs</h2>\n        <p class="muted small">Check the values below, then run the prediction.</p>\n        <dl class="review" id="reviewList"></dl>\n      </section>\n      <div class="btn-row">\n        <button type="button" class="btn ghost" id="prevBtn">← Previous</button>\n        <button type="submit" class="btn primary" id="predictBtn" {{ \'disabled\' if model_error }}>Predict Burnout Risk</button>\n      </div>\n    </div>\n  </div>\n\n  <aside class="side-panel card reveal" style="--d:.2s">\n    <img class="float" src="{{ url_for(\'static\', filename=\'images/assistant.svg\') }}" alt="AI study assistant illustration" width="220" height="220">\n    <h3>Study assistant</h3>\n    <p class="muted small">Fill in realistic values. Every field uses the same ranges and categories the model was trained on.</p>\n    <ul class="mini-list">\n      <li>Dropdowns use the model\'s exact categories</li>\n      <li>Numbers stay inside the dataset range</li>\n      <li>Nothing is rounded before prediction</li>\n    </ul>\n  </aside>\n</form>\n{% endblock %}\n{% block scripts %}<script>window.SW_DEFAULTS = {{ values|tojson }};</script>{% endblock %}\n', 'result.html': '{% extends "base.html" %}\n{% block title %}Prediction Result{% endblock %}\n{% block content %}\n{% set C = 439.82 %}\n<div class="page-head reveal">\n  <div><h1 class="page-title">Prediction Result</h1>\n  <p class="muted">Prediction #{{ rec.id }} · {{ rec.time }}</p></div>\n</div>\n\n<div class="result-grid">\n  <section class="card result-main reveal">\n    <div class="result-top">\n      <div>\n        <span class="eyebrow">Predicted Burnout Risk</span>\n        <div class="risk risk-{{ rec.risk|lower }}"><i class="status"></i>{{ rec.risk }} Risk</div>\n        <p class="muted small">Highest-probability class from the Logistic Regression model.</p>\n      </div>\n      <img class="float result-art" src="{{ url_for(\'static\', filename=\'images/wellbeing.svg\') }}" alt="Student studying illustration" width="190" height="165">\n    </div>\n\n    <div class="prob-wrap">\n      <div class="bars">\n        <h3>Probability breakdown</h3>\n        {% for lab in CLASS_DISPLAY %}\n        <div class="bar-row">\n          <div class="bar-label"><span><i class="status s-{{ lab|lower }}"></i>{{ lab }} Risk</span><b>{{ \'%.1f\'|format(rec.probs[lab]*100) }}%</b></div>\n          <div class="bar"><span class="fill f-{{ lab|lower }}" style="--w:{{ \'%.2f\'|format(rec.probs[lab]*100) }}%"></span></div>\n        </div>\n        {% endfor %}\n      </div>\n      <div class="donut">\n        <svg viewBox="0 0 200 200" role="img" aria-label="Probability donut chart">\n          <circle cx="100" cy="100" r="70" class="ring-bg"/>\n          {% set ns = namespace(off=0) %}\n          {% for lab in CLASS_DISPLAY %}\n            {% set ln = rec.probs[lab] * C %}\n            <circle cx="100" cy="100" r="70" class="ring seg-{{ lab|lower }}" transform="rotate(-90 100 100)"\n              style="--c:{{ C }};stroke-dasharray:{{ \'%.2f\'|format(ln) }} {{ \'%.2f\'|format(C - ln) }};stroke-dashoffset:-{{ \'%.2f\'|format(ns.off) }}"/>\n            {% set ns.off = ns.off + ln %}\n          {% endfor %}\n          <text x="100" y="97" text-anchor="middle" class="d-big">{{ \'%.0f\'|format(rec.probs[rec.risk]*100) }}%</text>\n          <text x="100" y="118" text-anchor="middle" class="d-small">{{ rec.risk }}</text>\n        </svg>\n      </div>\n    </div>\n\n    <div class="btn-row left">\n      <a class="btn primary" href="{{ url_for(\'predict_page\') }}">New Prediction</a>\n      <a class="btn ghost" href="{{ url_for(\'history_page\') }}">View History</a>\n      <a class="btn ghost" href="{{ url_for(\'history_page\', view=rec.id) }}#details">View Full Summary</a>\n      <a class="btn ghost" href="{{ url_for(\'report\', rid=rec.id) }}">Download Report</a>\n    </div>\n  </section>\n\n  <aside class="card summary reveal" style="--d:.1s">\n    <h3>Your Input Summary</h3>\n    <dl class="review">\n      {% for n in FEATURE_ORDER %}<div><dt>{{ LABELS[n] }}</dt><dd>{{ display(n, rec.inputs[n]) }}</dd></div>{% endfor %}\n    </dl>\n    <a class="link" href="{{ url_for(\'predict_page\', **{\'from\': rec.id}) }}">Edit these inputs →</a>\n  </aside>\n</div>\n<section class="card reveal">\n  <h3>What this prediction represents</h3>\n  <p>For the values you entered, the model gives <b>{{ rec.risk }} Risk</b> the highest probability, <b>{{ \'%.1f\'|format(rec.probs[rec.risk]*100) }}%</b>. The three probabilities together add up to 100%.</p>\n  <p class="muted small">This is a supervised machine-learning estimate based only on the entered information. It is not a diagnosis or a guaranteed outcome, and it does not show which individual input caused the result.</p>\n</section>\n<p class="note reveal">This is a statistical estimate from a machine-learning model trained on a 50,000-record dataset. It is not a medical diagnosis and has not been clinically validated.</p>\n{% endblock %}\n'}

EMBEDDED_ASSETS = {'css/style.css': ':root{\n  --deep:#1B3C53; --med:#234C6A; --steel:#456882; --beige:#D2C1B6;\n  --text:#F4EEEA; --muted:#B9C7D2; --line:rgba(210,193,182,.16);\n  --good:#7FC8A0; --mid:#E0BE7C; --bad:#E07A70;\n  --radius:18px; --shadow:0 14px 34px rgba(8,22,33,.35);\n}\n*{box-sizing:border-box}\nhtml{scroll-behavior:smooth;background:#173549}\nbody{margin:0;font-family:"Inter","Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;color:var(--text);\n  background:radial-gradient(1100px 600px at 80% -10%,#2a5878 0%,transparent 60%),linear-gradient(160deg,#1B3C53,#173549);\n  background-attachment:fixed;min-height:100vh;overflow-x:hidden;line-height:1.55}\nimg{max-width:100%;height:auto}\na{color:inherit}\nh1,h2,h3,h4{margin:0 0 .5rem;line-height:1.15}\np{margin:.4rem 0 .8rem}\n.muted{color:var(--muted)} .small{font-size:.9rem}\n.accent{color:var(--beige)}\n\n/* ambient background */\n.bg-glow{position:fixed;inset:0;pointer-events:none;z-index:0;overflow:hidden}\n.orb{position:absolute;border-radius:50%;filter:blur(70px);opacity:.35;animation:drift 18s ease-in-out infinite}\n.o1{width:380px;height:380px;background:var(--steel);left:-80px;top:30%}\n.o2{width:320px;height:320px;background:var(--beige);opacity:.12;right:-60px;bottom:-60px;animation-delay:-8s}\n.dot{position:absolute;width:5px;height:5px;border-radius:50%;background:var(--beige);opacity:.25;animation:rise linear infinite}\n@keyframes drift{50%{transform:translate(40px,-30px)}}\n@keyframes rise{from{transform:translateY(0);opacity:0}15%{opacity:.35}to{transform:translateY(-110vh);opacity:0}}\n.d0{left:6%;bottom:-10px;animation-duration:19s}.d1{left:14%;bottom:-10px;animation-duration:25s;animation-delay:-6s}\n.d2{left:23%;bottom:-10px;animation-duration:21s;animation-delay:-12s}.d3{left:31%;bottom:-10px;animation-duration:28s;animation-delay:-3s}\n.d4{left:40%;bottom:-10px;animation-duration:23s;animation-delay:-15s}.d5{left:48%;bottom:-10px;animation-duration:26s;animation-delay:-9s}\n.d6{left:56%;bottom:-10px;animation-duration:20s;animation-delay:-4s}.d7{left:63%;bottom:-10px;animation-duration:27s;animation-delay:-17s}\n.d8{left:71%;bottom:-10px;animation-duration:22s;animation-delay:-8s}.d9{left:78%;bottom:-10px;animation-duration:24s;animation-delay:-13s}\n.d10{left:85%;bottom:-10px;animation-duration:29s;animation-delay:-2s}.d11{left:91%;bottom:-10px;animation-duration:21s;animation-delay:-11s}\n.d12{left:96%;bottom:-10px;animation-duration:26s;animation-delay:-7s}.d13{left:2%;bottom:-10px;animation-duration:30s;animation-delay:-19s}\n\n/* brand + nav */\n.brand{display:flex;align-items:center;gap:.6rem;text-decoration:none;font-weight:800;letter-spacing:.04em;font-size:1.1rem}\n.brand b{color:var(--beige)}\n.topbar{position:relative;z-index:5;display:flex;align-items:center;justify-content:space-between;\n  max-width:1240px;margin:0 auto;padding:1.1rem 1.6rem}\n.topnav{display:flex;gap:.4rem}\n.topnav a{text-decoration:none;color:var(--muted);padding:.5rem .95rem;border-radius:999px;font-weight:600;font-size:.95rem;transition:.2s}\n.topnav a:hover{color:var(--text);background:rgba(69,104,130,.35)}\n.topnav a.active{color:var(--deep);background:var(--beige)}\n.menu-btn{display:none;background:none;border:1px solid var(--line);border-radius:10px;padding:9px 10px;cursor:pointer}\n.menu-btn span{display:block;width:20px;height:2px;background:var(--beige);margin:4px 0;transition:.2s}\n\n.layout-side{display:grid;grid-template-columns:250px 1fr}\n.sidebar{position:sticky;top:0;height:100vh;z-index:5;background:linear-gradient(180deg,#183548,#12293a);\n  border-right:1px solid var(--line);padding:1.4rem 1rem;display:flex;flex-direction:column;gap:1.4rem}\n.sidenav{display:flex;flex-direction:column;gap:.3rem}\n.sidenav a{display:flex;align-items:center;gap:.75rem;text-decoration:none;color:var(--muted);padding:.75rem .9rem;border-radius:12px;font-weight:600;transition:.2s}\n.sidenav a svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}\n.sidenav a:hover{background:rgba(69,104,130,.3);color:var(--text);transform:translateX(3px)}\n.sidenav a.active{background:var(--med);color:var(--beige);box-shadow:inset 3px 0 0 var(--beige)}\n.badge{margin-left:auto;font-style:normal;font-size:.75rem;background:var(--beige);color:var(--deep);border-radius:999px;padding:1px 8px;font-weight:700}\n.side-foot{margin-top:auto;text-align:center;font-size:.8rem;color:var(--muted)}\n.side-art{opacity:.9}\n\n.main{position:relative;z-index:2;max-width:1240px;width:100%;margin:0 auto;padding:1.4rem 1.6rem 3rem;min-width:0}\n.layout-side .main{max-width:1100px;padding-top:2rem}\n\n/* hero */\n.hero{display:grid;grid-template-columns:1.2fr 1fr;align-items:center;gap:1rem;padding:1.5rem 0 1rem;min-height:520px}\n.hero h1{font-size:clamp(2.5rem,4.6vw,3.6rem);font-weight:800;letter-spacing:-.025em;line-height:1.1;margin:1.1rem 0 1.1rem}\n.lead{font-size:1.1rem;color:var(--muted);max-width:30em}\n.hero-actions{display:flex;gap:.9rem;flex-wrap:wrap;margin-top:1.6rem}\n.hero-art img{width:100%;max-width:640px;margin-left:auto;display:block}\n.pill{display:inline-flex;align-items:center;gap:.5rem;padding:.4rem .9rem;border-radius:999px;border:1px solid var(--line);background:rgba(35,76,106,.6);font-size:.85rem;color:var(--beige);font-weight:600}\n.pulse{width:8px;height:8px;border-radius:50%;background:var(--beige);box-shadow:0 0 0 0 rgba(210,193,182,.6);animation:pulse 2s infinite}\n@keyframes pulse{70%{box-shadow:0 0 0 10px rgba(210,193,182,0)}100%{box-shadow:0 0 0 0 rgba(210,193,182,0)}}\n.float{animation:float 6s ease-in-out infinite}\n@keyframes float{50%{transform:translateY(-10px)}}\n\n/* cards */\n.card{background:linear-gradient(180deg,rgba(35,76,106,.92),rgba(30,66,92,.92));border:1px solid var(--line);border-radius:var(--radius);\n  padding:1.5rem;box-shadow:var(--shadow);margin-bottom:1.3rem;transition:transform .25s,border-color .25s}\n.card:hover{border-color:rgba(210,193,182,.34)}\n.feature-row{display:grid;grid-template-columns:repeat(3,1fr);gap:1.1rem;margin:.5rem 0 1.3rem}\n.feature{display:flex;gap:1rem;align-items:center;margin:0;padding:1.2rem 1.3rem}\n.feature:hover{transform:translateY(-4px)}\n.feature h3{font-size:1.05rem;margin-bottom:.15rem}.feature p{margin:0;color:var(--muted);font-size:.88rem}\n.f-ico{flex:none;width:48px;height:48px;border-radius:14px;background:rgba(210,193,182,.14);display:grid;place-items:center}\n.f-ico svg{width:24px;height:24px;fill:none;stroke:var(--beige);stroke-width:2;stroke-linecap:round;stroke-linejoin:round}\n.model-card h2{font-size:1.3rem;margin-bottom:1rem}\n.kv-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:0}\n.kv-grid dt,.review dt{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}\n.kv-grid dd{margin:.2rem 0 0;font-weight:700;font-size:1.05rem}\n.foot{text-align:center;color:var(--muted);font-size:.82rem;padding:1rem 0 0}\n\n/* buttons */\n.btn{display:inline-flex;align-items:center;justify-content:center;gap:.5rem;border:1px solid transparent;border-radius:12px;padding:.8rem 1.4rem;font:inherit;font-weight:700;cursor:pointer;text-decoration:none;transition:transform .2s,box-shadow .2s,background .2s;color:var(--text)}\n.btn:hover{transform:translateY(-2px)}\n.btn:active{transform:translateY(0)}\n.btn.primary{background:var(--beige);color:#14303f;box-shadow:0 8px 20px rgba(210,193,182,.22)}\n.btn.primary:hover{box-shadow:0 12px 26px rgba(210,193,182,.38);background:#e0d2c9}\n.btn.ghost{background:rgba(69,104,130,.25);border-color:var(--line)}\n.btn.ghost:hover{background:rgba(69,104,130,.5)}\n.btn.danger{background:rgba(224,122,112,.14);border-color:rgba(224,122,112,.5);color:#f2b4ad}\n.btn.danger:hover{background:rgba(224,122,112,.28)}\n.btn.big{padding:1rem 1.8rem;font-size:1.05rem}\n.btn:disabled{opacity:.5;cursor:not-allowed;transform:none}\n.btn-row{display:flex;gap:.8rem;justify-content:flex-end;flex-wrap:wrap;margin:.4rem 0 1rem}\n.btn-row.left{justify-content:flex-start;margin-top:1.4rem}\n.link{color:var(--beige);font-weight:600;text-decoration:none}.link:hover{text-decoration:underline}\n\n/* page head */\n.page-head{display:flex;justify-content:space-between;align-items:center;gap:1rem;margin-bottom:1.2rem}\n.page-title{font-size:clamp(1.8rem,3vw,2.3rem);font-weight:800}\n.head-art{flex:none}\n.eyebrow{font-size:.78rem;text-transform:uppercase;letter-spacing:.12em;color:var(--beige);font-weight:700}\n\n/* steps */\n.steps{display:flex;gap:1rem;list-style:none;margin:0 0 1.2rem;padding:0}\n.steps li{display:flex;align-items:center;gap:.6rem;color:var(--muted);font-weight:600;padding:.5rem 1rem;border-radius:999px;border:1px solid var(--line);background:rgba(35,76,106,.4);transition:.3s}\n.steps li span{display:grid;place-items:center;width:24px;height:24px;border-radius:50%;background:var(--steel);color:#fff;font-size:.8rem}\n.steps li.on{color:var(--deep);background:var(--beige);border-color:var(--beige)}\n.steps li.on span{background:var(--deep);color:var(--beige)}\n\n/* form */\n.form-grid{display:grid;grid-template-columns:1fr 280px;gap:1.3rem;align-items:start}\n.form-main{min-width:0}\n.form-card h2{font-size:1.15rem;display:flex;align-items:center;gap:.7rem;margin-bottom:1.1rem}\n.num{display:grid;place-items:center;width:30px;height:30px;border-radius:9px;background:var(--beige);color:var(--deep);font-size:.9rem;font-weight:800}\n.fields{display:grid;grid-template-columns:1fr 1fr;gap:1.1rem 1.4rem}\n.fields.one{grid-template-columns:1fr}\n.field label{display:flex;align-items:center;gap:.5rem;font-weight:600;font-size:.92rem;margin-bottom:.4rem}\n.tip{position:relative;display:inline-grid;place-items:center;width:17px;height:17px;border-radius:50%;background:rgba(210,193,182,.2);color:var(--beige);font-size:.7rem;cursor:help}\n.tip::after{content:attr(data-tip);position:absolute;left:50%;bottom:140%;transform:translateX(-50%) translateY(4px);width:210px;background:#0f2635;color:var(--text);border:1px solid var(--line);padding:.55rem .7rem;border-radius:10px;font-weight:500;font-size:.8rem;line-height:1.35;opacity:0;pointer-events:none;transition:.2s;z-index:10}\n.tip:hover::after,.tip:focus::after{opacity:1;transform:translateX(-50%)}\nselect,input[type=number]{width:100%;background:#173a52;color:var(--text);border:1px solid rgba(210,193,182,.28);border-radius:12px;padding:.7rem .85rem;font:inherit;transition:.2s}\nselect:focus,input[type=number]:focus{outline:none;border-color:var(--beige);box-shadow:0 0 0 3px rgba(210,193,182,.2)}\nselect{appearance:none;background-image:linear-gradient(45deg,transparent 50%,var(--beige) 50%),linear-gradient(135deg,var(--beige) 50%,transparent 50%);background-position:calc(100% - 20px) 55%,calc(100% - 14px) 55%;background-size:6px 6px;background-repeat:no-repeat;padding-right:2.2rem}\noption{background:#173a52;color:var(--text)}\n.num-row{display:grid;grid-template-columns:1fr 110px;gap:.8rem;align-items:center}\ninput[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:99px;background:linear-gradient(90deg,var(--beige) var(--p,50%),rgba(69,104,130,.6) var(--p,50%));outline:none}\ninput[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:var(--beige);border:3px solid var(--deep);cursor:pointer;transition:transform .15s}\ninput[type=range]::-webkit-slider-thumb:hover{transform:scale(1.2)}\ninput[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:var(--beige);border:3px solid var(--deep);cursor:pointer}\n.range-note{color:var(--muted);font-size:.76rem}\n.err{display:block;color:#f2b4ad;font-size:.82rem;margin-top:.25rem}\n.has-error input,.has-error select{border-color:var(--bad)}\n.side-panel{text-align:center;position:sticky;top:1.5rem}\n.side-panel img{margin:-.5rem auto .3rem;display:block}\n.mini-list{text-align:left;color:var(--muted);font-size:.85rem;padding-left:1.1rem;margin:.5rem 0 0}\n.mini-list li{margin:.3rem 0}\n.review{margin:1rem 0 0;display:grid;gap:.2rem}\n.review>div{display:flex;justify-content:space-between;gap:1rem;padding:.55rem 0;border-bottom:1px solid var(--line)}\n.review dd{margin:0;font-weight:700;text-align:right}\n.review.cols{grid-template-columns:1fr 1fr;column-gap:2rem}\n.compare-forms{display:grid;grid-template-columns:1fr 1fr;gap:1.3rem}\n\n/* result */\n.result-grid{display:grid;grid-template-columns:1.6fr 1fr;gap:1.3rem;align-items:start}\n.result-top{display:flex;justify-content:space-between;align-items:center;gap:1rem}\n.risk{display:flex;align-items:center;gap:.8rem;font-size:clamp(2rem,4vw,2.8rem);font-weight:800;margin:.35rem 0 .3rem}\n.risk.sm{font-size:1.9rem}\n.status{display:inline-block;width:13px;height:13px;border-radius:50%;flex:none}\n.risk-low .status,.s-low,.chip-low .status{background:var(--good);box-shadow:0 0 12px rgba(127,200,160,.7)}\n.risk-medium .status,.s-medium,.chip-medium .status{background:var(--mid);box-shadow:0 0 12px rgba(224,190,124,.7)}\n.risk-high .status,.s-high,.chip-high .status{background:var(--bad);box-shadow:0 0 12px rgba(224,122,112,.7)}\n.s-low,.s-medium,.s-high{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:.5rem}\n.result-art{flex:none}\n.prob-wrap{display:grid;grid-template-columns:1fr 210px;gap:1.5rem;align-items:center;margin-top:1.2rem}\n.bars h3{font-size:1rem;margin-bottom:.9rem}\n.bar-row{margin-bottom:.95rem}\n.bar-label{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:.35rem}\n.bar{height:11px;border-radius:99px;background:rgba(15,38,53,.55);overflow:hidden}\n.fill{display:block;height:100%;width:var(--w);border-radius:99px;animation:grow 1.1s cubic-bezier(.2,.8,.2,1) both}\n.f-low{background:linear-gradient(90deg,#5aa981,var(--good))}.f-medium{background:linear-gradient(90deg,#c19c55,var(--mid))}.f-high{background:linear-gradient(90deg,#c25a50,var(--bad))}\n@keyframes grow{from{width:0}}\n.donut svg{width:100%;height:auto;display:block}\n.ring-bg{fill:none;stroke:rgba(15,38,53,.55);stroke-width:26}\n.ring{fill:none;stroke-width:26;animation:draw 1.2s ease-out both}\n.seg-low{stroke:var(--good)}.seg-medium{stroke:var(--mid)}.seg-high{stroke:var(--bad)}\n@keyframes draw{from{stroke-dasharray:0 var(--c)}}\n.d-big{font-size:30px;font-weight:800;fill:var(--text)}.d-small{font-size:12px;fill:var(--muted)}\n.summary h3{font-size:1.1rem}\n.note{color:var(--muted);font-size:.85rem}\n\n/* table */\n.table-card{padding:.6rem 1rem}\n.table-scroll{overflow-x:auto}\n.tbl{width:100%;border-collapse:collapse;min-width:520px}\n.tbl th{text-align:left;font-size:.76rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);padding:.8rem .7rem;border-bottom:1px solid var(--line)}\n.tbl td{padding:.8rem .7rem;border-bottom:1px solid rgba(210,193,182,.08)}\n.tbl tr:hover td{background:rgba(69,104,130,.2)}\n.tbl tr.sel td{background:rgba(210,193,182,.1)}\n.chip{display:inline-flex;align-items:center;gap:.45rem;padding:.2rem .7rem;border-radius:999px;background:rgba(15,38,53,.5);font-weight:700;font-size:.85rem}\n.chip .status{width:9px;height:9px}\n.toolbar{display:flex;gap:.8rem;justify-content:flex-end;margin-bottom:1rem}\n.empty{text-align:center;padding:2.5rem 1rem}\n.empty img{margin:0 auto 1rem;display:block}\n\n/* compare */\n.compare-results{display:grid;grid-template-columns:1fr 1fr;gap:1.3rem}\n.cmp{margin-bottom:1.3rem}\n\n/* about */\n.flow{display:flex;align-items:stretch;gap:.7rem;flex-wrap:wrap;margin:1rem 0}\n.node{flex:1;min-width:150px;background:rgba(15,38,53,.45);border:1px solid var(--line);border-radius:14px;padding:1rem;font-weight:700;display:flex;flex-direction:column;gap:.4rem;transition:.25s}\n.node:hover{transform:translateY(-4px);border-color:var(--beige)}\n.node b{display:grid;place-items:center;width:26px;height:26px;border-radius:8px;background:var(--steel);font-size:.8rem}\n.node.hl{background:rgba(210,193,182,.16);border-color:rgba(210,193,182,.5)}.node.hl b{background:var(--beige);color:var(--deep)}\n.arrow{align-self:center;color:var(--beige);font-size:1.4rem}\n.two-col{display:grid;grid-template-columns:1fr 1fr;gap:1.3rem}\n.kv-list{margin:1rem 0 0}.kv-list>div{display:flex;justify-content:space-between;padding:.5rem 0;border-bottom:1px solid var(--line)}\n.kv-list dt{color:var(--muted)}.kv-list dd{margin:0;font-weight:700}\n.feat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1.4rem}\n.feat-grid h4{color:var(--beige);font-size:.95rem;margin-bottom:.6rem}\n.feat-grid ul,.plain{list-style:none;margin:0;padding:0}\n.feat-grid li{margin-bottom:.8rem}.feat-grid li b{display:block;font-size:.93rem}.feat-grid li span{color:var(--muted);font-size:.85rem}\n.plain li{padding:.45rem 0 .45rem 1.3rem;position:relative}\n.plain li::before{content:"";position:absolute;left:0;top:.95rem;width:7px;height:7px;border-radius:50%;background:var(--beige)}\n\n/* messages, modal, loader */\n.flash{padding:.85rem 1.1rem;border-radius:12px;margin-bottom:1rem;border:1px solid var(--line);background:rgba(35,76,106,.8)}\n.flash.error{border-color:rgba(224,122,112,.6);background:rgba(224,122,112,.14)}\n.flash.success{border-color:rgba(127,200,160,.5);background:rgba(127,200,160,.12)}\n.modal,.loader{position:fixed;inset:0;background:rgba(8,22,33,.7);backdrop-filter:blur(4px);display:grid;place-items:center;z-index:50}\n.modal[hidden],.loader[hidden]{display:none}\n.modal-box,.loader-box{background:var(--med);border:1px solid var(--line);border-radius:var(--radius);padding:1.6rem;max-width:380px;width:90%;text-align:center;box-shadow:var(--shadow)}\n.spinner{width:46px;height:46px;border-radius:50%;border:4px solid rgba(210,193,182,.25);border-top-color:var(--beige);margin:0 auto 1rem;animation:spin .9s linear infinite}\n@keyframes spin{to{transform:rotate(360deg)}}\n\n/* entrance */\n.reveal{opacity:0;transform:translateY(16px);animation:reveal .7s cubic-bezier(.2,.8,.2,1) forwards;animation-delay:var(--d,0s)}\n@keyframes reveal{to{opacity:1;transform:none}}\nbody{animation:page .45s ease both}\n@keyframes page{from{opacity:0}to{opacity:1}}\n\n/* responsive */\n@media (max-width:1020px){\n  .hero{grid-template-columns:1fr;min-height:0}\n  .hero-art{order:-1}.hero-art img{max-width:520px;margin:0 auto}\n  .form-grid,.result-grid{grid-template-columns:1fr}\n  .side-panel{display:none}\n  .feat-grid{grid-template-columns:1fr}\n}\n@media (max-width:860px){\n  .layout-side{display:block}\n  .sidebar{position:relative;height:auto;flex-direction:column;gap:0;padding:.9rem 1rem}\n  .side-head{display:flex;justify-content:space-between;align-items:center}\n  .sidenav{display:none;margin-top:.8rem}.sidenav.open{display:flex}\n  .side-foot{display:none}\n  .menu-btn{display:block}\n  .topbar{flex-wrap:wrap}\n  .topnav{display:none;width:100%;flex-direction:column;margin-top:.7rem}.topnav.open{display:flex}\n  .feature-row,.kv-grid{grid-template-columns:1fr 1fr}\n}\n@media (max-width:640px){\n  .main{padding:1rem 1rem 2.5rem}\n  .feature-row,.kv-grid,.fields,.compare-forms,.compare-results,.two-col,.prob-wrap,.review.cols{grid-template-columns:1fr}\n  .result-art,.head-art{display:none}\n  .donut{max-width:200px;margin:0 auto}\n  .arrow{display:none}\n  .btn-row .btn{flex:1}\n  .steps li{font-size:.85rem;padding:.4rem .7rem}\n}\n@media (prefers-reduced-motion:reduce){\n  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}\n  .reveal{opacity:1;transform:none}\n}\n', 'js/app.js': '(function () {\n  "use strict";\n  var $ = function (s, r) { return (r || document).querySelector(s); };\n  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };\n\n  // mobile menu\n  var mb = $("[data-menu]");\n  if (mb) mb.addEventListener("click", function () {\n    var nav = $("#mainnav"); var open = nav.classList.toggle("open");\n    mb.setAttribute("aria-expanded", open);\n  });\n\n  // slider <-> number input sync (the number box is what gets submitted)\n  function paint(r) {\n    var min = parseFloat(r.min), max = parseFloat(r.max), v = parseFloat(r.value);\n    r.style.setProperty("--p", (isNaN(v) ? 0 : (v - min) / (max - min) * 100) + "%");\n  }\n  $$("input.rng").forEach(function (r) {\n    var box = document.getElementById(r.dataset["for"]);\n    paint(r);\n    r.addEventListener("input", function () { box.value = r.value; paint(r); });\n    box.addEventListener("input", function () {\n      var v = parseFloat(box.value);\n      if (!isNaN(v)) { r.value = Math.min(Math.max(v, r.min), r.max); paint(r); }\n    });\n  });\n\n  // modals\n  $$("[data-open]").forEach(function (b) {\n    b.addEventListener("click", function () { document.getElementById(b.dataset.open).hidden = false; });\n  });\n  $$("[data-close]").forEach(function (b) {\n    b.addEventListener("click", function () { b.closest(".modal").hidden = true; });\n  });\n  $$(".modal").forEach(function (m) {\n    m.addEventListener("click", function (e) { if (e.target === m) m.hidden = true; });\n  });\n\n  // two-step prediction form\n  var form = $("#pform");\n  if (form) {\n    var s1 = $("#step1"), s2 = $("#step2"), steps = $$("#steps li");\n    var setStep = function (n) {\n      s1.hidden = n !== 1; s2.hidden = n !== 2;\n      steps.forEach(function (li) { li.classList.toggle("on", li.dataset.step === String(n)); });\n      window.scrollTo({ top: 0, behavior: "smooth" });\n    };\n    var check = function () {\n      var ok = true;\n      $$("#step1 input[type=number]").forEach(function (i) {\n        var f = i.closest(".field"), old = $(".err.js", f); if (old) old.remove();\n        f.classList.remove("has-error");\n        var v = parseFloat(i.value), bad = i.value.trim() === "" || isNaN(v) || v < parseFloat(i.min) || v > parseFloat(i.max);\n        if (bad) {\n          ok = false; f.classList.add("has-error");\n          var m = document.createElement("small"); m.className = "err js";\n          m.textContent = "Enter a value between " + i.min + " and " + i.max + ".";\n          f.appendChild(m);\n        }\n      });\n      if (!ok) { var first = $(".has-error", s1); if (first) first.scrollIntoView({ behavior: "smooth", block: "center" }); }\n      return ok;\n    };\n    $("#nextBtn").addEventListener("click", function () {\n      if (!check()) return;\n      var list = $("#reviewList"); list.innerHTML = "";\n      $$("#step1 .field").forEach(function (f) {\n        var el = $("select, input[type=number]", f), lab = $("label", f).childNodes[0].textContent;\n        var row = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");\n        dt.textContent = lab; dd.textContent = el.value; row.appendChild(dt); row.appendChild(dd); list.appendChild(row);\n      });\n      setStep(2);\n    });\n    $("#prevBtn").addEventListener("click", function () { setStep(1); });\n    $("#resetBtn").addEventListener("click", function () {\n      form.reset();\n      $$("#step1 input.rng").forEach(function (r) {\n        var box = document.getElementById(r.dataset["for"]); r.value = box.value; paint(r);\n      });\n      $$(".err.js").forEach(function (e) { e.remove(); });\n      $$(".has-error").forEach(function (e) { e.classList.remove("has-error"); });\n    });\n    form.addEventListener("submit", function (e) {\n      if (!check()) { e.preventDefault(); setStep(1); return; }\n      $("#loader").hidden = false;\n    });\n    // if the server sent back errors, show step 1 (already visible by default)\n  }\n\n  var cform = $("#cform");\n  if (cform) cform.addEventListener("submit", function () { $("#loader").hidden = false; });\n\n  window.addEventListener("pageshow", function () { var l = $("#loader"); if (l) l.hidden = true; });\n\n  // scroll to results after compare\n  if (location.hash === "#results" && $("#results")) $("#results").scrollIntoView();\n})();\n', 'images/assistant.svg': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" width="240" height="240">\n<style>\n.f{animation:f 5s ease-in-out infinite}.s{animation:s 2.6s ease-in-out infinite}.s2{animation:s 2.6s ease-in-out infinite -1.3s}\n.e{animation:e 4s infinite;transform-origin:120px 98px}.a{animation:a 2s ease-in-out infinite}\n@keyframes f{50%{transform:translateY(-8px)}}@keyframes s{0%,100%{opacity:.2;transform:scale(.7)}50%{opacity:1;transform:scale(1)}}\n@keyframes e{0%,92%,100%{transform:scaleY(1)}96%{transform:scaleY(.1)}}@keyframes a{50%{opacity:.4}}\n</style>\n<circle cx="120" cy="124" r="96" fill="#456882" opacity=".28"/>\n<circle cx="120" cy="124" r="70" fill="#234C6A" opacity=".6"/>\n<g class="f">\n<line x1="120" y1="40" x2="120" y2="58" stroke="#D2C1B6" stroke-width="5" stroke-linecap="round"/><circle class="a" cx="120" cy="36" r="7" fill="#D2C1B6"/>\n<rect x="72" y="58" width="96" height="78" rx="24" fill="#D2C1B6"/>\n<rect x="82" y="70" width="76" height="52" rx="16" fill="#16324a"/>\n<g class="e"><circle cx="102" cy="98" r="8" fill="#D2C1B6"/><circle cx="138" cy="98" r="8" fill="#D2C1B6"/></g>\n<path d="M108 114c8 6 16 6 24 0" stroke="#D2C1B6" stroke-width="3.5" fill="none" stroke-linecap="round"/>\n<rect x="60" y="82" width="10" height="28" rx="5" fill="#456882"/><rect x="170" y="82" width="10" height="28" rx="5" fill="#456882"/>\n<rect x="88" y="142" width="64" height="52" rx="18" fill="#456882"/>\n<rect x="106" y="156" width="28" height="20" rx="6" fill="#D2C1B6" opacity=".9"/><path d="M112 166h16" stroke="#456882" stroke-width="3" stroke-linecap="round"/>\n<path d="M88 152c-16 4-22 18-18 30" stroke="#D2C1B6" stroke-width="9" fill="none" stroke-linecap="round"/>\n<path d="M152 152c16 4 22 18 18 30" stroke="#D2C1B6" stroke-width="9" fill="none" stroke-linecap="round"/>\n</g>\n<g class="f" style="animation-delay:-2s"><rect x="150" y="26" width="64" height="38" rx="12" fill="#D2C1B6"/><path d="M162 64l-4 12 14-12z" fill="#D2C1B6"/>\n<circle class="s" cx="168" cy="45" r="4" fill="#234C6A"/><circle class="s2" cx="182" cy="45" r="4" fill="#234C6A"/><circle class="s" cx="196" cy="45" r="4" fill="#234C6A"/></g>\n<path class="s" d="M36 70l4 10 10 4-10 4-4 10-4-10-10-4 10-4z" fill="#D2C1B6"/>\n<path class="s2" d="M204 150l3 7 7 3-7 3-3 7-3-7-7-3 7-3z" fill="#D2C1B6"/>\n<ellipse cx="120" cy="216" rx="46" ry="6" fill="#0f2536" opacity=".45"/>\n</svg>\n', 'images/hero.svg': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 520" width="680" height="520">\n<style>\n.fl{animation:fl 6s ease-in-out infinite}.fl2{animation:fl 7.5s ease-in-out infinite -2s}.fl3{animation:fl 5.5s ease-in-out infinite -4s}\n@keyframes fl{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}\n.pu{animation:pu 3s ease-in-out infinite}.pu2{animation:pu 3s ease-in-out infinite -1.2s}.pu3{animation:pu 3s ease-in-out infinite -2.1s}\n@keyframes pu{0%,100%{opacity:.35}50%{opacity:1}}\n.cone{animation:cone 4s ease-in-out infinite}@keyframes cone{50%{opacity:.5}}\n.sway{transform-origin:205px 335px;animation:sw 5s ease-in-out infinite}@keyframes sw{50%{transform:rotate(2.5deg)}}\n.blink{animation:bl 5s infinite;transform-origin:350px 168px}@keyframes bl{0%,94%,100%{transform:scaleY(1)}97%{transform:scaleY(.1)}}\n.bar1{animation:b 3.2s ease-in-out infinite;transform-origin:bottom}.bar2{animation:b 3.2s ease-in-out infinite -1s}.bar3{animation:b 3.2s ease-in-out infinite -2s}\n@keyframes b{50%{opacity:.6}}\n</style>\n<defs>\n<radialGradient id="glow" cx="50%" cy="48%" r="55%"><stop offset="0" stop-color="#456882" stop-opacity=".75"/><stop offset="1" stop-color="#234C6A" stop-opacity="0"/></radialGradient>\n<linearGradient id="scr" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#16324a"/><stop offset="1" stop-color="#0f2536"/></linearGradient>\n</defs>\n<circle cx="340" cy="250" r="250" fill="url(#glow)"/>\n<circle cx="340" cy="250" r="200" fill="none" stroke="#456882" stroke-opacity=".35" stroke-dasharray="3 9"/>\n\n<!-- neural network, top-left -->\n<g stroke="#D2C1B6" stroke-opacity=".35" stroke-width="1.3" fill="none">\n<path d="M70 110 130 80M70 110 130 140M70 110 130 200M130 80 190 110M130 140 190 110M130 140 190 170M130 200 190 170M190 110 240 140M190 170 240 140"/></g>\n<g fill="#D2C1B6"><circle class="pu" cx="70" cy="110" r="6"/><circle class="pu2" cx="130" cy="80" r="6"/><circle class="pu3" cx="130" cy="140" r="6"/><circle class="pu" cx="130" cy="200" r="6"/>\n<circle class="pu2" cx="190" cy="110" r="6"/><circle class="pu3" cx="190" cy="170" r="6"/><circle class="pu" cx="240" cy="140" r="7" fill="#fff"/></g>\n\n<!-- floating risk card, top-right -->\n<g class="fl">\n<rect x="495" y="70" width="150" height="104" rx="16" fill="#234C6A" stroke="#456882" stroke-width="2"/>\n<text x="511" y="96" font-family="Segoe UI,Arial,sans-serif" font-size="12" font-weight="700" fill="#D2C1B6">BURNOUT RISK</text>\n<rect x="511" y="108" width="118" height="8" rx="4" fill="#173a52"/><rect x="511" y="108" width="52" height="8" rx="4" fill="#7FC8A0"/>\n<rect x="511" y="124" width="118" height="8" rx="4" fill="#173a52"/><rect x="511" y="124" width="34" height="8" rx="4" fill="#E0BE7C"/>\n<rect x="511" y="140" width="118" height="8" rx="4" fill="#173a52"/><rect x="511" y="140" width="18" height="8" rx="4" fill="#E07A70"/>\n<circle cx="618" cy="90" r="6" fill="#D2C1B6" class="pu"/>\n</g>\n<!-- floating chip, left -->\n<g class="fl2"><rect x="38" y="262" width="82" height="54" rx="14" fill="#234C6A" stroke="#456882" stroke-width="2"/>\n<path d="M52 300 68 284 80 292 104 272" stroke="#D2C1B6" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></g>\n<g class="fl3"><circle cx="602" cy="262" r="30" fill="#234C6A" stroke="#456882" stroke-width="2"/>\n<text x="602" y="270" text-anchor="middle" font-family="Segoe UI,Arial,sans-serif" font-size="22" font-weight="800" fill="#D2C1B6">AI</text></g>\n\n<!-- desk -->\n<rect x="40" y="382" width="600" height="26" rx="9" fill="#D2C1B6"/>\n<rect x="40" y="402" width="600" height="8" rx="4" fill="#b3a196"/>\n<rect x="90" y="410" width="18" height="100" rx="4" fill="#456882"/><rect x="572" y="410" width="18" height="100" rx="4" fill="#456882"/>\n\n<!-- books -->\n<rect x="64" y="354" width="120" height="28" rx="5" fill="#456882"/><rect x="64" y="362" width="120" height="3" fill="#D2C1B6" opacity=".7"/>\n<rect x="74" y="328" width="104" height="26" rx="5" fill="#D2C1B6"/><rect x="74" y="336" width="104" height="3" fill="#456882" opacity=".6"/>\n<rect x="84" y="303" width="88" height="25" rx="5" fill="#234C6A" stroke="#456882" stroke-width="2"/><rect x="92" y="312" width="40" height="3" fill="#D2C1B6" opacity=".8"/>\n\n<!-- plant -->\n<g class="sway"><path d="M205 338c-30-30-28-62-6-84 8 30 12 54 6 84z" fill="#5d8aa3"/><path d="M205 338c26-24 40-52 28-80-18 24-28 50-28 80z" fill="#456882"/><path d="M205 338c-8-40 2-68 18-92 2 34-4 62-18 92z" fill="#7fa3b8"/></g>\n<path d="M186 336h38l-5 46h-28z" fill="#D2C1B6"/><rect x="183" y="332" width="44" height="8" rx="3" fill="#e4d6cc"/>\n\n<!-- student: behind the laptop -->\n<path d="M236 384c0-52 22-84 62-92h104c40 8 62 40 62 92z" fill="#456882"/>\n<path d="M312 292c8 14 28 14 36 0z" fill="#b3a196" opacity="0"/>\n<rect x="334" y="242" width="32" height="44" rx="12" fill="#e3d3c8"/>\n<circle cx="350" cy="190" r="48" fill="#e3d3c8"/>\n<path d="M300 186c-6-52 28-66 52-66 34 0 54 24 48 66-8-22-18-34-48-34-22 0-42 8-52 34z" fill="#0f2a3b"/>\n<path d="M296 190v14" stroke="#D2C1B6" stroke-width="12" stroke-linecap="round" opacity="0"/>\n<path d="M298 196c-4-60 28-84 54-84s56 22 50 84" fill="none" stroke="#D2C1B6" stroke-width="8" stroke-linecap="round"/>\n<rect x="288" y="190" width="18" height="34" rx="9" fill="#D2C1B6"/><rect x="394" y="190" width="18" height="34" rx="9" fill="#D2C1B6"/>\n<g class="blink"><circle cx="334" cy="196" r="4.5" fill="#0f2a3b"/><circle cx="366" cy="196" r="4.5" fill="#0f2a3b"/></g>\n<path d="M338 214c8 8 16 8 24 0" fill="none" stroke="#0f2a3b" stroke-width="3" stroke-linecap="round"/>\n<circle cx="322" cy="208" r="6" fill="#d9a89b" opacity=".45"/><circle cx="378" cy="208" r="6" fill="#d9a89b" opacity=".45"/>\n\n<!-- laptop -->\n<rect x="258" y="262" width="184" height="118" rx="12" fill="#D2C1B6"/>\n<rect x="266" y="270" width="168" height="102" rx="7" fill="url(#scr)"/>\n<g stroke="#D2C1B6" stroke-opacity=".55" stroke-width="1.2"><path d="M286 296 310 284M286 296 310 308M310 284 334 296M310 308 334 296"/></g>\n<g fill="#D2C1B6"><circle class="pu" cx="286" cy="296" r="4"/><circle class="pu2" cx="310" cy="284" r="4"/><circle class="pu3" cx="310" cy="308" r="4"/><circle class="pu" cx="334" cy="296" r="4.5" fill="#fff"/></g>\n<rect class="bar1" x="352" y="324" width="12" height="36" rx="3" fill="#D2C1B6"/><rect class="bar2" x="370" y="306" width="12" height="54" rx="3" fill="#456882"/><rect class="bar3" x="388" y="314" width="12" height="46" rx="3" fill="#D2C1B6"/><rect class="bar1" x="406" y="292" width="12" height="68" rx="3" fill="#6f93ac"/>\n<rect x="282" y="324" width="56" height="5" rx="2.5" fill="#456882"/><rect x="282" y="336" width="40" height="5" rx="2.5" fill="#456882"/><rect x="282" y="348" width="48" height="5" rx="2.5" fill="#456882"/>\n<path d="M232 380h236l-14 14H246z" fill="#b3a196"/>\n<rect x="232" y="378" width="236" height="6" rx="3" fill="#e4d6cc"/>\n<!-- hands -->\n<ellipse cx="300" cy="392" rx="18" ry="9" fill="#e3d3c8"/><ellipse cx="400" cy="392" rx="18" ry="9" fill="#e3d3c8"/>\n\n<!-- lamp -->\n<ellipse cx="552" cy="382" rx="34" ry="8" fill="#234C6A"/>\n<path d="M552 380V310L520 258" stroke="#D2C1B6" stroke-width="7" fill="none" stroke-linecap="round" stroke-linejoin="round"/>\n<circle cx="552" cy="310" r="6" fill="#456882"/>\n<path d="M494 238 538 226l22 38-44 12z" fill="#D2C1B6"/>\n<path d="M504 268 560 262 598 382H470z" fill="#D2C1B6" opacity=".12" class="cone"/>\n</svg>\n', 'images/logo.svg': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><rect width="48" height="48" rx="12" fill="#234C6A"/><rect x="1" y="1" width="46" height="46" rx="11" fill="none" stroke="#456882" stroke-width="2"/>\n<path d="M10 17c5-2 10-1 14 2v18c-4-3-9-4-14-2z" fill="#D2C1B6"/><path d="M38 17c-5-2-10-1-14 2v18c4-3 9-4 14-2z" fill="#a8b8c4"/>\n<circle cx="24" cy="12" r="3" fill="#D2C1B6"/><circle cx="15" cy="9" r="2" fill="#456882"/><circle cx="33" cy="9" r="2" fill="#456882"/>\n<path d="M24 12 15 9M24 12l9-3" stroke="#D2C1B6" stroke-width="1.4"/></svg>\n', 'images/wellbeing.svg': '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 230" width="260" height="230">\n<style>\n.f{animation:f 6s ease-in-out infinite}.h{animation:h 1.6s ease-in-out infinite;transform-origin:42px 50px}\n.p{animation:p 3s ease-in-out infinite}.sw{transform-origin:222px 150px;animation:sw 5s ease-in-out infinite}\n@keyframes f{50%{transform:translateY(-7px)}}@keyframes h{50%{transform:scale(1.18)}}@keyframes p{50%{opacity:.4}}@keyframes sw{50%{transform:rotate(3deg)}}\n</style>\n<circle cx="130" cy="118" r="100" fill="#456882" opacity=".28"/>\n<rect x="20" y="176" width="220" height="14" rx="6" fill="#D2C1B6"/><rect x="40" y="188" width="10" height="38" rx="3" fill="#456882"/><rect x="210" y="188" width="10" height="38" rx="3" fill="#456882"/>\n<!-- plant -->\n<g class="sw"><path d="M222 152c-20-18-18-40-4-54 5 20 8 36 4 54z" fill="#6f93ac"/><path d="M222 152c16-14 26-32 18-50-12 16-18 32-18 50z" fill="#456882"/></g>\n<path d="M210 150h24l-3 26h-18z" fill="#D2C1B6"/>\n<!-- student -->\n<path d="M70 176c0-34 14-54 40-58h22c26 4 40 24 40 58z" fill="#456882"/>\n<rect x="110" y="96" width="22" height="28" rx="9" fill="#e3d3c8"/>\n<circle cx="121" cy="78" r="30" fill="#e3d3c8"/>\n<path d="M90 76c-4-34 18-44 32-44 22 0 36 16 30 44-6-14-12-22-30-22-14 0-24 6-32 22z" fill="#0f2a3b"/>\n<circle cx="110" cy="82" r="3.2" fill="#0f2a3b"/><circle cx="132" cy="82" r="3.2" fill="#0f2a3b"/>\n<path d="M112 94c6 5 12 5 18 0" fill="none" stroke="#0f2a3b" stroke-width="2.6" stroke-linecap="round"/>\n<circle cx="104" cy="92" r="4.5" fill="#d9a89b" opacity=".45"/><circle cx="138" cy="92" r="4.5" fill="#d9a89b" opacity=".45"/>\n<!-- open book -->\n<path d="M62 176c14-8 32-8 48 0V150c-16-8-34-8-48 0z" fill="#D2C1B6"/><path d="M158 176c-14-8-32-8-48 0V150c16-8 34-8 48 0z" fill="#e4d6cc"/>\n<path d="M110 150v26" stroke="#456882" stroke-width="2"/>\n<g stroke="#456882" stroke-width="2" stroke-linecap="round" opacity=".7"><path d="M72 160h26M72 168h20M124 160h26M124 168h20"/></g>\n<!-- heart pulse card -->\n<g class="f"><rect x="14" y="22" width="88" height="56" rx="14" fill="#234C6A" stroke="#456882" stroke-width="2"/>\n<path class="h" d="M42 46c-7-8-18 0-10 9l10 9 10-9c8-9-3-17-10-9z" fill="#D2C1B6"/>\n<path d="M60 52h8l4-8 6 16 4-8h8" stroke="#D2C1B6" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/></g>\n<g class="f" style="animation-delay:-3s"><circle cx="212" cy="50" r="26" fill="#234C6A" stroke="#456882" stroke-width="2"/>\n<circle cx="212" cy="50" r="14" fill="none" stroke="#D2C1B6" stroke-width="3"/><path d="M212 42v8l6 4" stroke="#D2C1B6" stroke-width="3" fill="none" stroke-linecap="round"/></g>\n<circle class="p" cx="170" cy="30" r="4" fill="#D2C1B6"/><circle class="p" cx="188" cy="100" r="3" fill="#D2C1B6" style="animation-delay:-1s"/>\n</svg>\n'}

ASSET_TYPES = {".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8",
               ".svg": "image/svg+xml"}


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
    # Confirmed by the project owner: No / False = 0 and Yes / True = 1.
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
    ("Weekly_GenAI_Hours", dict(unit="hours", min=0, max=40, step=0.1, default=10)),
    ("Traditional_Study_Hours", dict(unit="hours", min=1, max=35.86, step=0.01, default=15)),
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
app = Flask(__name__, static_folder=None)
app.jinja_loader = DictLoader(EMBEDDED_TEMPLATES)
logging.basicConfig(level=logging.INFO)
if MODEL_ERROR:
    app.logger.error("STUDYWISE startup problem: %s", MODEL_ERROR)
else:
    app.logger.info("Model loaded. classes_=%s", CLASS_ORDER)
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
@app.route("/static/<path:filename>", endpoint="static")
def static_files(filename):
    body = EMBEDDED_ASSETS.get(filename)
    if body is None:
        abort(404)
    ext = os.path.splitext(filename)[1]
    return Response(body, mimetype=ASSET_TYPES.get(ext, "text/plain").split(";")[0],
                    headers={"Content-Type": ASSET_TYPES.get(ext, "text/plain")})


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


@app.errorhandler(500)
def server_error(_e):
    return ("<h1>Something went wrong</h1><p>The error was written to the server log. "
            "<a href='/'>Back to home</a></p>"), 500


@app.errorhandler(404)
def not_found(_e):
    return render_template("home.html", layout="top"), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
