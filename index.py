# Import required libraries
import cv2
import pytesseract
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("hate_speech_dataset.csv")

# Dataset should contain:
# tweet or text column
# label column (0 = Hate, 1 = Offensive, 2 = Neutral)

print(data.head())

# -----------------------------
# 2. Clean Text Function
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

data["text"] = data["text"].apply(clean_text)

# -----------------------------
# 3. Convert Text to Features
# -----------------------------
x = data["text"]
y = data["label"]

cv = CountVectorizer()
X = cv.fit_transform(x)

# -----------------------------
# 4. Train Test Split
# -----------------------------
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# -----------------------------
# 5. Train Model
# -----------------------------
model = DecisionTreeClassifier()
model.fit(x_train, y_train)

# -----------------------------
# 6. Meme Image Text Extraction
# -----------------------------
def extract_text_from_meme(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    text = pytesseract.image_to_string(gray)
    return text

# -----------------------------
# 7. Predict Hate Speech
# -----------------------------
def predict_meme(image_path):
    text = extract_text_from_meme(image_path)

    cleaned = clean_text(text)
    vector = cv.transform([cleaned])

    prediction = model.predict(vector)

    if prediction == 0:
        print("Hate Speech Detected")
    elif prediction == 1:
        print("Offensive Language")
    else:
        print("Neutral Content")

# -----------------------------
# 8. Test with Meme
# -----------------------------
predict_meme("meme.jpg")