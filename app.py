 
from flask import Flask, render_template, request
import pickle
import numpy as np

# Load trained Random Forest Classifier model
filename = 'heart-disease-prediction-model.pkl'
model = pickle.load(open(filename, 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('main.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
         
        def safe_int(value):
            return int(value) if value not in [None, '', '----select option----'] else 0

        def safe_float(value):
            return float(value) if value not in [None, '', '----select option----'] else 0.0

        # Collect form data
        age = safe_int(request.form.get('age'))
        sex = safe_int(request.form.get('sex'))
        cp = safe_int(request.form.get('cp'))
        trestbps = safe_int(request.form.get('trestbps'))
        chol = safe_int(request.form.get('chol'))
        fbs = safe_int(request.form.get('fbs'))
        restecg = safe_int(request.form.get('restecg'))
        thalach = safe_int(request.form.get('thalach'))
        exang = safe_int(request.form.get('exang'))
        oldpeak = safe_float(request.form.get('oldpeak'))
        slope = safe_int(request.form.get('slope'))
        ca = safe_int(request.form.get('ca'))
        thal = safe_int(request.form.get('thal'))

       
        data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                          thalach, exang, oldpeak, slope, ca, thal]])
        my_prediction = model.predict(data)[0]
        print(my_prediction)

        my_prediction = model.predict(data)[0]
        return render_template('result.html', prediction=int(my_prediction))


    except Exception as e:
        return render_template('result.html', prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
