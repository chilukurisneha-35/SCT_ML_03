import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# -----------------------------
# STEP 1: Load Dataset
# -----------------------------

data_path = "train"
data = []
labels = []

print("Loading images...")

for file in os.listdir(data_path):
    img_path = os.path.join(data_path, file)

    try:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64, 64))
        data.append(img.flatten())

        if "cat" in file:
            labels.append(0)
        else:
            labels.append(1)
    except:
        pass

data = np.array(data)
labels = np.array(labels)

print("Dataset Loaded!")

# -----------------------------
# STEP 2: Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 3: Scaling
# -----------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# STEP 4: Train SVM
# -----------------------------

print("Training SVM...")
model = SVC(kernel='linear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")

# -----------------------------
# STEP 5: Prediction + Pixel Graph
# -----------------------------

while True:
    print("\nEnter image path to predict (or type 'exit'):")
    user_input = input("Image Path: ")

    if user_input.lower() == "exit":
        break

    if not os.path.exists(user_input):
        print("File not found!")
        continue

    # Read image
    img = cv2.imread(user_input, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (64, 64))

    # Show Image
    plt.figure()
    plt.imshow(img_resized, cmap='gray')
    plt.title("Input Image")
    plt.axis("off")
    plt.show()

    # Pixel Intensity Histogram
    plt.figure()
    plt.hist(img_resized.ravel(), bins=256)
    plt.title("Pixel Intensity Distribution")
    plt.xlabel("Pixel Value (0-255)")
    plt.ylabel("Frequency")
    plt.show()

    # Prediction
    img_flat = img_resized.flatten().reshape(1, -1)
    img_scaled = scaler.transform(img_flat)
    prediction = model.predict(img_scaled)

    if prediction[0] == 0:
        print("Prediction: CAT 🐱")
    else:
        print("Prediction: DOG 🐶")