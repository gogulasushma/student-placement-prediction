import joblib

# Load trained model
model = joblib.load("model.pkl")

# New student data
student = [[8.2, 80, 1]]

# Prediction
result = model.predict(student)

if result[0] == 1:
    print("Placed")
else:
    print("Not Placed")