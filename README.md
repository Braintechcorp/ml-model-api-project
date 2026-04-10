README

Friday, April 10, 2026

#Overview

This project demonstrates a simple machine learning pipeline that includes data processing, model training, and model evaluation. 
and as a REST API.

The system trains a classification model using the Iris dataset and exposes the trained model through an API that allows users 
to send flower measurements and receive a prediction.

#Dataset
The project uses the Iris dataset, a publicly available dataset commonly used in machine learning for classification tasks.

The dataset contains measurements of Iris flowers, including:

Sepal length and width, Petal length and width

The goal of the model is to classify the species of Iris flowers based on these features.

#Machine Learning Pipeline

The pipeline consists of the following steps:

1. Data Processing (feature scaling using 	StandardScaler)
2. Model Training (Logistic Regression is used as 	the classification algorithm)
3. Model Evaluation (The model is evaluated using an accuracy score on a test dataset.
4. Model Serialization (The trained model is saved as model.pkl using joblib).

#REST API deployment 
(The trained model is deployed using FastAPI as a REST API.

The API allows users to send feature values and receive predictions from the trained model.

#API Endpoint
GET /predict

Parameters:

sepal_length
sepal_width
petal_length
petal_width

Example request:

/predict?sepal_length=5.1&sepal_width=3.5&petal_length=1.4&petal_width=0.2

The API will return a predicted class label.

##Running the Project

Step 1: Install dependencies

pip install -r requirements.txt

Step 2: Train the model

python trainmodel.py

This will create the trained model file:

model.pkl

Step 3: Start the API server

uvicorn api: app --reload

Step 4: Open API documentation

http://127.0.0.1/docs



Monitoring Model Performance

When machine learning models are deployed in production, their performance can degrade over time due to changes in data patterns. 
This phenomenon is known as model drift degradation.

To monitor this, the following strategies can be utilized:

1. Performance Monitoring
	Track metrics such as accuracy, precision, 	and recall over time.
2. Data Drift Detection
	Monitor changes in input data distribution compared to the training dataset.
3. Logging Predictions
	Store prediction inputs and outputs for later analysis.
4. Retraining the Model
	Periodically retrain the model using updated data to maintain accuracy.
