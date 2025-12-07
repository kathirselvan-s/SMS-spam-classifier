📢 SMS Spam Classifier – Machine Learning Project

A complete end-to-end SMS Spam Classification system built using Python, scikit-learn, and TF-IDF.
This model analyzes any incoming message and predicts whether it is “ham” (normal) or “spam” (fraud/advertisement).

👤 Author

Name: Kathirselvan
Email: skathirselvan12@gmail.com

🚀 Project Overview

This project trains a machine learning model to classify SMS messages into two categories:

ham – genuine / non-spam messages

spam – promotional or scam messages

It uses TF-IDF vectorization + Naive Bayes classifier, which is a widely used combination for text classification tasks.

You can pass any new message after training, and the model will detect if it is spam.

🧠 How the Project Works (Complete Working Process)
1. Dataset Preparation

The dataset must contain two columns:

Column	Meaning
v1	label (ham/spam)
v2	message text

Example:

ham    Ok lar... Joking wif u oni...
spam   Free entry in 2 a wkly comp to win FA Cup final tkts...


The CSV file is loaded and renamed to:

label

text

2. Data Splitting

The dataset is split into:

80% training data

20% testing data

This helps evaluate the model’s accuracy.

3. Text Vectorization (TF-IDF)

Before feeding text into the model, messages must be converted into numerical form.

The project uses:

TfidfVectorizer(stop_words="english")


TF-IDF gives importance to meaningful words and reduces noise.

4. Model Training

A Multinomial Naive Bayes classifier is used because:

✔ Works extremely well on text
✔ Fast
✔ Requires low resources
✔ High accuracy

This is wrapped inside a scikit-learn Pipeline for cleaner workflow.

5. Model Evaluation

The model is tested on unseen data, and accuracy is printed.
Typical accuracy ranges between 96% – 98%.

6. Saving the Model

After training, the model is saved as:

sms_spam_model.pkl


This allows prediction without retraining each time.

7. Predicting New Messages

A separate script (predict.py) loads the saved model and predicts:

ham

spam

Example:

Enter message: Win a FREE ticket by calling now!
Prediction: spam

📂 Project Structure
sms-spam-classifier/
│
├── sms.csv                  # Dataset (ham/spam)
├── train_model.py           # Training script
├── predict.py               # Prediction script
└── README.md                # Documentation

🛠️ Requirements

Install dependencies using:

pip install pandas scikit-learn joblib nltk

🧪 Training the Model

Run:

python train_model.py


Expected output:

Accuracy: 0.97
Model saved successfully!

🔍 Predicting New Messages

Run:

python predict.py


Example usage:

Enter message: I will meet you at 6 pm
Prediction: ham

Enter message: Claim your free reward now! Click here
Prediction: spam


Type exit to quit the program.

📌 Code Used in the Project
Training (train_model.py)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("sms.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("nb", MultinomialNB())
])

model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

joblib.dump(model, "sms_spam_model.pkl")

print("Model saved successfully!")

Prediction (predict.py)
import joblib

model = joblib.load("sms_spam_model.pkl")

while True:
    msg = input("\nEnter message: ")

    if msg.lower() == "exit":
        break

    prediction = model.predict([msg])[0]
    print("Prediction:", prediction)

🏁 Conclusion

This project provides a complete working SMS Spam Detection system. It is:

✔ Simple
✔ Fast
✔ Accurate
✔ Suitable for resume & portfolio
✔ Beginner-friendly

You can extend it using:

Deep learning (LSTM/BERT)

Mobile/web integration

Flask/FastAPI deployment