# Insurance-Claim-Prediction-
A key challenge for the insurance industry is to charge each customer an appropriate premium for the risk they represent. The ability to predict a correct claim amount has a significant impact on insurer's management decisions and financial statements. Predicting the cost of claims in an insurance company is a real-life problem.

## Project Overview

Insurance companies must accurately estimate the potential claim amount for each customer to determine appropriate premiums and manage financial risk. This project builds a Machine Learning model that predicts insurance claim amounts based on customer health and lifestyle factors.
The model analyzes various attributes such as age, BMI, smoking habits, health conditions, and lifestyle factors to predict the expected insurance claim cost.
A Streamlit-based web application is developed to provide an interactive interface where users can input customer details and instantly get predicted claim amounts.

## Problem Statement
A major challenge in the insurance industry is assigning the correct premium to customers based on their risk profile. Incorrect estimation can lead to financial loss or unfair pricing.
This project aims to predict insurance claim costs more accurately using machine learning techniques, helping insurance companies make better decisions.

## Tech Stack
1) Python
2) Machine Learning (Scikit-Learn)
3) Pandas & NumPy
4) Streamlit (UI & Deployment)
5) Matplotlib / Seaborn for visualization

## Dataset Features

The dataset contains customer health, lifestyle, and demographic information.
Main Features:
1) Age
2) Sex
3) Weight
4) BMI
5) Hereditary Diseases
6) Smoker Status
7) City
8) Blood Pressure
9) Diabetes
10) Regular Exercise
11) Job Title
12) Height (calculated)
13) BMI Category (derived)

Target Variable:
Claim Amount

## Machine Learning Algorithms Used

#### The following models were implemented and evaluated:
Baseline Model: Linear Regression
Final Model: Random Forest Regressor
These models help identify important factors influencing insurance claims and provide accurate predictions.

## Application Features

Predict insurance claim amount based on user inputs
Automatic BMI calculation and BMI category classification
Ability to retrain the model with new data
Predict claims for new customers in real-time
Interactive Streamlit web interface

## Model Performance
The trained model achieved strong predictive performance:
R² Score: 95% – 97%
Mean Squared Error (MSE): 564 – 610
This indicates the model explains most of the variance in insurance claim costs.

## Business Impact
This system can support insurance companies by:
1) Automating claim cost estimation
2) Reducing manual effort and human errors
3) Improving customer-specific premium pricing
4) Enabling faster decision-making
5) Enhancing risk assessment and financial planning
