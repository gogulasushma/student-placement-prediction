from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    try:
        # take inputs from form
        aptitude = float(request.form['aptitude'])
        cgpa = float(request.form['cgpa'])
        internship = float(request.form['internship'])

        # convert into model input
        features = np.array([[aptitude, cgpa, internship]])

        prediction = model.predict(features)

        if prediction[0] == 1:
            result = "Placed 🎉"
        else:
            result = "Not Placed ❌"

        return render_template('index.html', prediction_text=result)

    except:
        return render_template('index.html', prediction_text="Error in input")

if __name__ == "__main__":
    app.run(debug=True)