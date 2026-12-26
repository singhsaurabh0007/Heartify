import os
import pickle
from flask import Flask, render_template, request, jsonify
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

# Load trained model and scaler using absolute paths relative to app.py
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

FEATURE_SPECS = [
    ("HighBP", int),
    ("HighChol", int),
    ("CholCheck", int),
    ("BMI", float),
    ("Smoker", int),
    ("Stroke", int),
    ("Diabetes", int),
    ("PhysActivity", int),
    ("Fruits", int),
    ("Veggies", int),
    ("HvyAlcoholConsump", int),
    ("AnyHealthcare", int),
    ("NoDocbcCost", int),
    ("GenHlth", int),
    ("MentHlth", int),
    ("PhysHlth", int),
    ("DiffWalk", int),
    ("Sex", int),
    ("Age", int),
    ("Education", int),
    ("Income", int),
]


def handle_prediction():
    try:
        features = [cast(request.form.get(name, 0)) for name, cast in FEATURE_SPECS]
        features_array = np.array([features])
        features_scaled = scaler.transform(features_array)

        prediction = model.predict(features_scaled)[0]
        result = (
            "Likely to have heart disease Please consult your doctor"
            if prediction == 1
            else "Unlikely to have heart disease"
        )

        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"result": result})

        return render_template("user_interface2.html", result=result)

    except Exception as e:
        error_message = f"Error: {str(e)}"
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"result": error_message}), 400

        return render_template("user_interface2.html", result=error_message), 400


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        return handle_prediction()
    return render_template("homepage.html")


@app.route("/index.html")
@app.route("/homepage.html")
def homepage_alias():
    return render_template("homepage.html")


@app.route("/predict", methods=["GET", "POST"])
@app.route("/user_interface2.html", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        return handle_prediction()
    return render_template("user_interface2.html", result="")


@app.route("/prevation.html")
@app.route("/prevention.html")
def prevention():
    return render_template("prevation.html")


@app.route("/login.html")
def login():
    return render_template("login.html")


@app.route("/menu_content.html")
def menu_content():
    return render_template("menu_content.html")


@app.route("/cardiologist.html")
def cardiologist():
    return render_template("cardiologist.html")


@app.route("/types.html")
def types():
    return render_template("types.html")


@app.route("/blood-pressure.html")
def blood_pressure():
    return render_template("blood-pressure.html")


@app.route("/physical-activity.html")
def physical_activity():
    return render_template("physical-activity.html")


@app.route("/stress-management.html")
def stress_management():
    return render_template("stress-management.html")


@app.route("/diet.html")
def diet():
    return render_template("diet.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)