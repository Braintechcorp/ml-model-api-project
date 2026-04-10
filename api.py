"""
api.py

This script creates a REST API that allows external users
to interact with the trained machine learning model.

The API loads the saved model and provides endpoints
that allow users to request predictions
"""

#Uvicorn is an ASGI server used to run FastAPI applications
import uvicorn

#FastAPI framework is used to build the REST API
from fastapi import FastAPI

#A joblib is used to load the trained machine learning model
import joblib

#---------------------------
#STEP 1: Create API instance
#---------------------------

"""
FastAPI() initializes the API application.

All API routes (endpoints) will be attached to this application.
"""

app = FastAPI()

#---------------------------
#STEP 2: Load training model
#---------------------------

"""
Load the previously trained model saved in "model.pkl".

This model will be used to generate predictions
when users send input data to the API.
"""
model = joblib.load("model.pkl")

#----------------------------
#STEP 3: Create home endpoint
#----------------------------

"""
This endpoint is accessed when users visit:

http://127.0.0.1:8000/

It confirms that the API server is running.
"""

@app.get("/")
def home():
    return {"message": "ML Model API is Running"}

#---------------------------
#STEP 4: Prediction endpoint
#---------------------------

"""
This endpoint receives feature values from a user
and returns a prediction from the machine learning model.

Input parameters:
- sepal_length
- sepal_width
- petal_length
- petal_width

These corresponds to the four features used in the Iris dataset.
"""

@app.get("/predict")
def predict(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float):

    #Arrange input data in the format expected by the model
    input_data = [[sepal_length, sepal_width, petal_length, petal_width]]

    # Use the trained model to make a prediction
    prediction = model.predict(input_data)

    #Return prediction as JSON response
    return {"prediction": int(prediction[0])}

#--------------------------
#STEP 5: Run the API server
#--------------------------

"""
This starts the API server locally.

host="127.0.0.1" means the API runs on your computer.
port=8000 is the port used to access the API.

After running, you open the URL below in your browser:
http://127.0.0.1:8000/docs

FastAPI automatically generates interactive documentation 
where users can test the API.
"""

uvicorn.run(app, host="127.0.0.1", port=8000)
