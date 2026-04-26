## Housing Price Prediction Project

## ABOUT
- This project is a simple machine learning attempt to predict house prices based on different features like area, number of bedrooms, bathrooms, and other property details. I also tried different models to see which one performs better.

## WHAT I DID

- I started by loading the dataset and checking what kind of data I was working with. Some columns were clean, but others needed a bit of fixing and encoding (especially the yes/no type features).

After that, I explored the data using visualizations to understand how different features relate to house prices.

Then I:

1. Split the data into training and testing sets (80/20)
2. Converted categorical values into numeric form
3. Applied feature scaling where needed
4. Trained multiple machine learning models

## MODELS USED

1. Linear Regression (simple baseline)
2. Decision Tree (more flexible but tends to overfit)
3. K-Nearest Neighbors (needed scaling to perform well)
4. KMeans (just for clustering and exploration)

## WHAT I OBSERVED

1. Linear Regression gave a decent baseline with great result because the house price has linear relationships with the features
2. Decision Tree performed well on training data but didn’t generalize properly (overfitting issue)
3. KNN actually improved a lot after feature scaling and tuning
4. Overall, Linear Regression  turned out to be the best model in my case after tuning

## EVALUATION

To compare models, I mainly used:

1. R² Score (how well the model explains variance)
2. RMSE (average prediction error)

## SAVING THE MODEL

After training, I saved the best model and scaler so I could reuse them later for predictions without retraining everything by the name of model.pkl and scaler.pkl

## HOW TO RUN
 - CMD

1. pip install pandas numpy matplotlib seaborn scikit-learn joblib
2. python main.py


### PACKAGES USED:

- cmd 
1. import pandas as pd
import  numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

2. from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cluster import KMeans

from sklearn.metrics import mean_squared_error, r2_score
import joblib

## FILES IN THIS PROJECT

1. housing.csv → dataset
2. model.pkl → trained model
3. scaler.pkl → saved scaler
4. main.py → full pipeline code

## WHAT WE CAN SEE

- How important data preprocessing is
- Why scaling matters (especially for KNN)
- How different models behave differently on the same dataset
- Why overfitting happens in decision trees

## CONCLUSION

This project focused on predicting house prices using different machine learning models. After evaluation, Linear Regression performed the best, giving the most reliable results on this dataset as the house price has linear relationships with the features and for this small dataset the Linear Regression gives the best score among all.

The project helped me understand data preprocessing, model training, and evaluation, along with key concepts like overfitting and feature scaling.

## AUTHOR

- Baburam Bista
-baburambista01@gmail.com