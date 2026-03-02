from flask import Flask, request, send_file
from flask_cors import CORS
import face_recognition
import pickle
import os
import pandas as pd
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Load trained model once
with open("face_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/mark_attendance", methods=["POST"])
def mark_attendance():

    if "image" not in request.files:
        return {"error": "No image uploaded"}, 400

    image_file = request.files["image"]
    image_path = "temp.jpg"
    image_file.save(image_path)

    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    present_people = []

    for encoding in face_encodings:
        probabilities = model.predict_proba([encoding])[0]
        max_prob = max(probabilities)
        predicted_class = model.classes_[probabilities.argmax()]

        if max_prob > 0.6:
            present_people.append(predicted_class)

    present_people = list(set(present_people))

    attendance_data = []

    for person in os.listdir("dataset"):
        roll_no, name = person.split("_", 1)

        if person in present_people:
            status = "Present"
        else:
            status = "Absent"

        attendance_data.append([roll_no, name, status])

    df = pd.DataFrame(attendance_data, columns=["Roll No", "Name", "Status"])

    filename = f"attendance.xlsx"
    df.to_excel(filename, index=False)

    return send_file(filename, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)