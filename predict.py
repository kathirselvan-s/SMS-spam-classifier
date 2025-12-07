import joblib

# Load trained model
model = joblib.load("sms_spam_model.pkl")

while True:
    msg = input("\nEnter message: ")

    if msg.lower() == "exit":
        break

    prediction = model.predict([msg])[0]
    print("Prediction:", prediction)
