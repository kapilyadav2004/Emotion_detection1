import pandas as pd
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# --------------------------------------------------
# Step 1: Preprocessing Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # keep only alphabets
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# --------------------------------------------------
# Step 2: Check if Model Exists
if os.path.exists("emotion_model.pkl") and os.path.exists("tfidf_vectorizer.pkl"):
    print("✅ Pre-trained model found! Loading directly...")
    model = joblib.load("emotion_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
else:
    print("⚡ No pre-trained model found. Training new model...")

    # Load Dataset
    data = pd.read_csv("hinglish_20k_dataset.csv")

    # Preprocess Dataset
    data["clean_text"] = data["text"].apply(clean_text)

    # TF-IDF
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
    X = vectorizer.fit_transform(data["clean_text"])
    y = data["emotion"]

    # Train Model
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X, y)

    # Save Model + Vectorizer
    joblib.dump(model, "emotion_model.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
    print("✅ Model trained and saved successfully!")

# --------------------------------------------------
# Step 3: Emoji Mapping
emotion_to_emoji = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲",
    "neutral": "😐"
}

# --------------------------------------------------
# Step 4: Test with Custom Input
while True:
    user_input = input("\n👉 Enter a Hinglish sentence (or 'exit' to quit): ")
    if user_input.lower() == "exit":
        break
    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    emoji = emotion_to_emoji.get(prediction, "❓")
    print(f"🎭 Detected Emotion: {prediction} {emoji}")
