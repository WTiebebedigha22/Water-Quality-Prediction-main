from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load the optimized pipeline
model = joblib.load("water_safety_model.pkl")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_waterQ', methods=['POST'])
def predict_waterQ():
    try:
        # 1. Collect inputs
        ph = float(request.form["ph"])
        hardness = float(request.form["hardness"])
        solids = float(request.form["solids"])
        chloramines = float(request.form["chloramines"])
        sulfate = float(request.form["sulfate"])
        conductivity = float(request.form["conductivity"])
        organicCarbon = float(request.form["organicCarbon"])
        trihalomethanes = float(request.form["trihalomethanes"])
        turbidity = float(request.form["turbidity"])

        input_values = np.array([[ph, hardness, solids, chloramines, sulfate, 
                                 conductivity, organicCarbon, trihalomethanes, turbidity]])

        # 2. Get probabilities [prob_of_unsafe, prob_of_safe]
        probabilities = model.predict_proba(input_values)[0]
        
        # 3. Always set confidence to the "Safe" probability (Index 1)
        # This allows the bar to show 20% for unsafe water.
        safe_probability = probabilities[1]
        display_confidence = round(safe_probability * 100, 1)

        # 4. Determine text label based on the 0.5 threshold
        if safe_probability >= 0.5:
            prediction_text = 'Safe'
        else:
            prediction_text = 'Unsafe'

        return render_template('result.html', 
                               prediction=prediction_text, 
                               confidence=display_confidence)

    except Exception as e:
        return f"Error in processing prediction: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)