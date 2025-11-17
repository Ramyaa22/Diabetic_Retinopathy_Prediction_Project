# pip install flask tensorflow pillow numpy

from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
from PIL import Image
import numpy as np
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# Load model
MODEL_PATH = "model/best_retinopathy_model.h5"
print("\n🔄 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model Loaded Successfully!\n")

# CLASS ORDER MUST MATCH MODEL TRAINING ORDER
CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]

# Symptoms and guidelines
DR_SYMPTOMS = {
    "No_DR": "No visible symptoms. Retina appears healthy.",
    "Mild": "Mild or no visual changes. Small retinal blood vessel changes.",
    "Moderate": "Leaking or blocked vessels, blurred vision, difficulty reading or seeing details.",
    "Severe": "Many blocked vessels, dark spots, floaters, high risk of vision loss.",
    "Proliferate_DR": "Abnormal new blood vessel growth, retinal bleeding, possible blindness."
}

DR_GUIDELINES = {
    "No_DR": "Maintain blood sugar, blood pressure, and cholesterol under control and annual screening.",
    "Mild": "Monitor regularly and control blood sugar. Schedule more frequent eye checkups (every 6–12 months).",
    "Moderate": "Consult an eye specialist. Laser treatment may be required.",
    "Severe": "Urgent treatment needed. High risk of permanent vision loss.",
    "Proliferate_DR": "Emergency treatment such as laser or surgery is required to prevent blindness."
}


# =======================
# IMAGE PREDICTION LOGIC
# =======================
def predict_image(filepath):
    img = Image.open(filepath).convert("RGB")

    # Resize using correct input shape
    img = img.resize((224, 224))

    # Convert to array and preprocess
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)  # << REQUIRED for correct prediction

    # Prediction
    probabilities = model.predict(img_array)[0]
    class_index = np.argmax(probabilities)
    predicted_class = CLASS_NAMES[class_index]

    # Debug info (see Terminal)
    print("\n=====================")
    print("📷 FILE:", filepath)
    print("📊 RAW MODEL OUTPUT:", probabilities)
    print("🏷 Predicted Class:", predicted_class)
    print("=====================\n")

    return predicted_class, probabilities.tolist()


# =======================
# ROUTES
# =======================
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    symptoms = None
    guideline = None
    image_path = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return render_template("prediction.html", error="No file selected")

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        prediction, probabilities = predict_image(filepath)

        symptoms = DR_SYMPTOMS[prediction]
        guideline = DR_GUIDELINES[prediction]
        image_path = filepath

    return render_template(
        "prediction.html",
        prediction=prediction,
        symptoms=symptoms,
        guideline=guideline,
        image_path=image_path,
    )


# STATIC PAGES
@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/dr")
def dr():
    return render_template("dr.html")

@app.route("/structure")
def structure():
    return render_template("structure.html")

@app.route("/diagnosis")
def diagnosis():
    return render_template("diagnosis.html")

@app.route("/symptoms")
def symptoms():
    return render_template("symptoms.html")

@app.route("/causes")
def causes():
    return render_template("causes.html")

@app.route("/prevention")
def prevention():
    return render_template("prevention.html")

@app.route("/treatment")
def treatment():
    return render_template("treatment.html")


# =======================
# APP RUNNER
# =======================
if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True)
