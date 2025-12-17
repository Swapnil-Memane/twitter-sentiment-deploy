from flask import Flask, request, jsonify, render_template
from pathlib import Path
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model and tokenizer
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = load_model(MODEL_DIR / "lstm_model.keras")

with open(MODEL_DIR / "lstm_tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 100

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        text = request.form.get("text")

        if not text:
            return render_template("result.html", 
                                   text="No text received",
                                   sentiment="Error",
                                   confidence=0)

        # Tokenize & pad
        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_LEN)

        # Predict
        pred = model.predict(padded)[0][0]
        sentiment = "Positive" if pred > 0.5 else "Negative"

        return render_template(
            "result.html",
            text=text,
            sentiment=sentiment,
            confidence=round(float(pred), 4)
        )

    except Exception as e:
        return render_template("result.html", 
                               text=str(e),
                               sentiment="Error",
                               confidence=0)


@app.route("/health")
def health():
    return jsonify({"status": "Model OK"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
