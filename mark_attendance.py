import face_recognition
import pickle
import os
import pandas as pd
from datetime import datetime

# Load trained model
with open("face_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load group image
image = face_recognition.load_image_file("group.jpg")

# Detect faces
face_locations = face_recognition.face_locations(image)
face_encodings = face_recognition.face_encodings(image, face_locations)

present_people = []

print("Recognizing faces...")

for encoding in face_encodings:
    probabilities = model.predict_proba([encoding])[0]
    max_prob = max(probabilities)
    predicted_class = model.classes_[probabilities.argmax()]

    # Set confidence threshold (try 0.6 to 0.7)
    if max_prob > 0.6:
        present_people.append(predicted_class)
    else:
        print("Unknown face detected")

# Remove duplicates
present_people = list(set(present_people))

attendance_data = []

# Loop through dataset folders to mark attendance
for person in os.listdir("dataset"):
    roll_no, name = person.split("_", 1)

    if person in present_people:
        status = "Present"
    else:
        status = "Absent"

    attendance_data.append([roll_no, name, status])

# Create DataFrame
df = pd.DataFrame(attendance_data, columns=["Roll No", "Name", "Status"])

# Save Excel
filename = f"attendance_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.xlsx"
df.to_excel(filename, index=False)

print("Attendance file created:", filename)