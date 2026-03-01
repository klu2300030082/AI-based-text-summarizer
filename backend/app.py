from flask import Flask, request, jsonify, render_template
from production_summarizer import ProductionSummarizer

app = Flask(__name__)
model = ProductionSummarizer()

# Serve frontend
@app.route("/")
def home():
    return render_template("index.html")

# API route
@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.json
    text = data["text"]

    summary = model.generate(text)

    return jsonify({"summary": summary})

if __name__ == "__main__":
    app.run(debug=True)