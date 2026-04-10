"""
trainmodel.py

This script builds a simple machine learning pipeline using scikit-learn.
The pipeline performs three main tasks:

1. Load a public dataset (Iris dataset)
2. Train a machine learning model
3. Evaluate the model and save it for later use

The saved model will later be used by the REST API to make predictions.
"""

"""import necessary libraries from scikit-learn for machine learning tasks."""
from sklearn.datasets import load_iris                  #Built-in dataset used for classification
from sklearn.model_selection import train_test_split    #Use to split dataset into training and testing sets
from sklearn.pipeline import Pipeline                   #Used to create a processing pipeline
from sklearn.preprocessing import StandardScaler        #Used to scale/normalize numerical features
from sklearn.linear_model import LogisticRegression     #Machine learning algorithm for classification
from sklearn.metrics import accuracy_score              #Used to measure model performance

#joblib is a library used to save and load trained machine learning models
import joblib

#------------------------
#STEP 1: Load the dataset
#------------------------

# load the Iris dataset from scikit-learn
data = load_iris()

#The dataset contains input features (measurements of flowers)
x = data.data

#The dataset contains target labels (types of flowers)
y = data.target

#-------------------------
#STEP 2: Split the dataset
#-------------------------

"""
Machine learning models must be evaluated on data they have never seen before.

training_test_split divides the dataset into:
- Training data (used to train the model)
- Test data (used to evaluate the model)

test_size=0.2 means:
20% of the dataset is reversed for testing.
805 is used for training
"""
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

#-----------------------
# STEP 3: Create a Piple
# ----------------------

"""
A pipeline is used to organize multiple processing steps.

In this pipeline we include:
1. Data scaling (StandardScaler)
2. Machine learning model (Logistic Regression)

The scaler standardizes feature values so that they have a mean of 0 and a standard deviation of 1. 
This often improves model performance.
"""

#Pipeline
pipeline = Pipeline([ ('scaler', StandardScaler()), ("model", LogisticRegression())
                      ])

#-----------------------
#STEP 4: Train the model
#-----------------------

"""
The model learns patterns from the training dataset
fit() trains the pipeline using the training data.
"""
pipeline.fit(x_train, y_train)

#--------------------------
#STEP 5: Evaluate the model
#--------------------------

"""
After training the model, we test it using the test data
to measure how well it performs on unseen data.
"""
#Make predictions using the testing data
predictions = pipeline.predict(x_test)

#Compare predictions with the true labels
accuracy = accuracy_score(y_test, predictions)

#Print the model accuracy
print("Accuracy", accuracy)

#----------------------
#STEP 6: Save the model
#----------------------

"""
Saving the trained model allows it to be reused later 
without retraining it every time.

The saved model will be used by the API to make predictions.
"""
#Save model
joblib.dump(pipeline, "model.pkl")