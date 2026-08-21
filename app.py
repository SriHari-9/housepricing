from flask import Flask, request, app, url_for, jsonify, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__) # starting the flask app

regmodel = pickle.load(open('regmodel.pkl', 'rb')) # loading the model
scaler = pickle.load(open('scaling.pkl', 'rb')) # loading the scaler

@app.route('/') # route to display the home page

def home():
    return render_template('index.html') # rendering the home page

@app.route('/predict_api', methods=['POST']) # route to show the predictions in a web UI

def predict_api():
    data = request.json['data'] # getting the data from the request
    print(data)
    print(np.array(list(data.values())).reshape(1,-1)) # reshaping the data into a 2D array
    new_data = scaler.transform(np.array(list(data.values())).reshape(1,-1)) # scaling the data
    output = regmodel.predict(new_data) # making predictions using the model
    print(output[0])
    return jsonify(output[0]) # returning the predictions as a json response


@app.route('/predict', methods=['POST']) # route to show the predictions in a web UI
def predict():
    data = [float(x) for x in request.form.values()] # getting the data from the form
    print(data)
    final_input = scaler.transform(np.array(data).reshape(1,-1)) # scaling the data
    print(final_input)
    output = regmodel.predict(final_input)[0] # making predictions using the model
    print(output)
    return render_template("index.html", prediction_text="The House Price Prediction is {}".format(output)) # rendering the predictions in the web UI

if __name__ == "__main__":
    app.run(debug=True) # running the app in debug mode


