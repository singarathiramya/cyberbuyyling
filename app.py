# ---------------- app.py ----------------
from flask import Flask, render_template, request, redirect, url_for
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from deep_translator import GoogleTranslator
from utils.youtube_fetch import get_all_comments
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
model = DistilBertForSequenceClassification.from_pretrained("models/distilbert_model")
tokenizer = DistilBertTokenizer.from_pretrained("models/distilbert_model")

# ---------------- TEXT PREDICTION ----------------
def predict(text):
    """Predict if a comment is bullying or safe, safely handling None or multilingual text."""
    if not text or not isinstance(text, str):
        return "Normal Comment"

    # Translate only if non-ASCII characters exist
    try:
        if not all(ord(c) < 128 for c in text):
            translated = GoogleTranslator(source='auto', target='en').translate(text)
            if translated:
                text = translated
    except:
        pass  # Use original text if translation fails

    if not text or not text.strip():
        return "Normal Comment"

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    pred = torch.argmax(outputs.logits).item()
    return "Cyberbullying Detected" if pred == 1 else "Normal Comment"

# ---------------- BAR CHART ----------------
def create_chart(bullying, safe):
    plt.figure(figsize=(6,4))
    plt.bar(["Bullying", "Safe"], [bullying, safe], color=["#f87171", "#60a5fa"])
    plt.title("Comment Analysis")
    chart_path = os.path.join("static", "chart.png")
    plt.savefig(chart_path)
    plt.close()
    return chart_path

# ---------------- HOME PAGE ----------------
@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        text = request.form.get("text", "")
        result = predict(text)
    return render_template("index.html", result=result)

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    # Dashboard will require prior analysis; redirect to home if no report
    if not os.path.exists("report.txt"):
        return redirect(url_for('home'))
    # Load report data
    with open("report.txt", encoding="utf-8") as f:
        report_lines = f.read().splitlines()
    # Optional: parse summary from report
    total, bullying, safe, toxicity = 0, 0, 0, 0
    for line in report_lines:
        if line.startswith("Total:"):
            total = int(line.split(":")[1].strip())
        elif line.startswith("Bullying:"):
            bullying = int(line.split(":")[1].strip())
        elif line.startswith("Safe:"):
            safe = int(line.split(":")[1].strip())
        elif line.startswith("Toxicity:"):
            toxicity = float(line.split(":")[1].replace("%","").strip())
    return render_template("dashboard.html",
                           total=total, bullying=bullying, safe=safe,
                           toxicity=toxicity,
                           results=None)  # results will be loaded in analyze_url

# ---------------- YOUTUBE ANALYSIS ----------------
@app.route("/analyze_url", methods=["POST"])
def analyze_url():
    url = request.form.get("url", "")
    if not url:
        return "Please provide a YouTube URL"

    try:
        comments = get_all_comments(url)
    except Exception as e:
        return f"Error fetching comments: {str(e)}"

    results = []
    bullying = 0

    for c in comments:
        if not c or not isinstance(c, str) or not c.strip():
            continue  # skip empty comments
        res = predict(c)
        if res == "Cyberbullying Detected":
            bullying += 1
        results.append({"text": c, "result": res})

    total = len(results)
    safe = total - bullying
    toxicity = round((bullying / total) * 100, 2) if total > 0 else 0

    # Save report
    with open("report.txt", "w", encoding="utf-8") as f:
        f.write("Cyberbullying Report\n\n")
        f.write(f"Total: {total}\nBullying: {bullying}\nSafe: {safe}\nToxicity: {toxicity}%\n\n")
        f.write("---- Bullying Comments ----\n")
        for r in results:
            if r["result"] == "Cyberbullying Detected":
                f.write(r["text"] + "\n")

    chart_path = create_chart(bullying, safe)

    return render_template("dashboard.html",
                           results=results,
                           total=total,
                           bullying=bullying,
                           safe=safe,
                           toxicity=toxicity,
                           chart_path=chart_path)

# ---------------- BAR CHART PAGE ----------------
@app.route("/analysis")
def analysis():
    chart_path = os.path.join("static", "chart.png")
    if not os.path.exists(chart_path):
        return "No analysis available. Please analyze some comments first."
    return render_template("analysis.html", chart_path="chart.png")

# ---------------- DOWNLOAD REPORT ----------------
@app.route("/download_report")
def download_report():
    try:
        return open("report.txt", encoding="utf-8").read()
    except:
        return "No report available."

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, threaded=True)
