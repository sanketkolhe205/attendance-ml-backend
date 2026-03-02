import face_recognition
import os
import numpy as np
from sklearn.svm import SVC
import pickle

DATASET_PATH = "dataset"

X = []
y = []

print("Reading dataset...")

for person_folder in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_folder)

    if not os.path.isdir(person_path):
        continue

    print(f"Processing {person_folder}")

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            X.append(encodings[0])
            y.append(person_folder)

print("Training classifier...")

model = SVC(kernel='rbf', probability=True, C=10, gamma='scale')
model.fit(X, y)

with open("face_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully and saved as face_model.pkl")