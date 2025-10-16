# ==============================
# 📘 SMS Spam Detection Project
# ==============================

# Importing Required Libraries
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ==========================
# Step 1: Data Loading
# ==========================
# Dataset: SMS Spam Collection (UCI Repository)
# You can download it from: https://archive.ics.uci.edu/ml/datasets/sms+spam+collection
# Save file as "spam.csv" in the same folder.

df = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'message']

print("✅ Dataset Loaded Successfully!")
print(df.head())

# ==========================
# Step 2: Exploratory Data Analysis (EDA)
# ==========================
print("\nData Info:")
print(df.info())
print("\nLabel Distribution:")
print(df['label'].value_counts())

# ==========================
# Step 3: Text Preprocessing
# ==========================
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()                              # Lowercase
    text = re.sub(r'[^a-z\s]', '', text)             # Remove punctuation/numbers
    text = " ".join([word for word in text.split() if word not in stop_words])  # Remove stopwords
    return text

df['cleaned'] = df['message'].apply(clean_text)
print("\n✅ Sample cleaned message:\n", df['cleaned'].head())

# ==========================
# Step 4: Feature Extraction
# ==========================
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['cleaned'])
y = df['label']

# ==========================
# Step 5: Train-Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\n✅ Data Split Complete!")

# ==========================
# Step 6: Model Training
# ==========================
model = MultinomialNB()
model.fit(X_train, y_train)

# ==========================
# Step 7: Model Evaluation
# ==========================
y_pred = model.predict(X_test)

print("\n🎯 Model Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ==========================
# Step 8: Visualization
# ==========================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==========================
# Step 9: Save Model & Vectorizer
# ==========================
joblib.dump(model, 'spam_model.pkl')
joblib.dump(tfidf, 'vectorizer.pkl')
print("\n💾 Model and vectorizer saved successfully!")

# ==========================
# Step 10: Test with New Message
# ==========================
def predict_message(message):
    cleaned = clean_text(message)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    return prediction

test_sms = [
    "Congratulations! You won a free ticket to Goa.",
    "Hey, are we meeting after class?",
    "Urgent! Call this number to claim your prize."
]

print("\n🧠 Testing on new SMS samples:")
for msg in test_sms:
    print(f"Message: {msg} --> Prediction: {predict_message(msg)}")

# ==========================
# Step 11: Optional UI (Streamlit)
# ==========================
# To create a simple web app, save below code as app.py and run:
# streamlit run app.py

"""
# Streamlit Code (Save as app.py)

import streamlit as st
import joblib
import re
from nltk.corpus import stopwords

model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

st.title("📱 SMS Spam Detection App")
message = st.text_area("Enter your SMS message here:")

if st.button("Check Message"):
    cleaned = clean_text(message)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    if prediction == 'spam':
        st.error("🚨 This message is SPAM!")
    else:
        st.success("✅ This message is HAM (Not Spam).")
"""
