import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Create reports directory
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv("emails.csv")

# Features and labels
X = df["text"]
y = df["label"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=1000
)

X_tfidf = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\n===== RESULTS =====")
print(f"Accuracy: {accuracy:.2f}")
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# Save report
report_path = "reports/phishing_report.txt"

with open(report_path, "w") as f:
    f.write("PHISHING EMAIL DETECTION REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Accuracy: {accuracy:.2f}\n\n")

    f.write("Confusion Matrix:\n")
    f.write(str(cm))
    f.write("\n\n")

    f.write("Classification Report:\n")
    f.write(report)

print(f"\nReport saved at: {report_path}")

# Test email
while True:
    email = input("\nEnter email text (or 'exit'): ")

    if email.lower() == "exit":
        break

    email_vector = vectorizer.transform([email])
    prediction = model.predict(email_vector)[0]

    print(f"Prediction: {prediction.upper()}")