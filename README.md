# Advanced Spam Email Detection System

## Project Overview

This project is an end-to-end spam email detection system built using
Python and modern machine learning frameworks. It classifies emails as
Spam or Not Spam and provides probability scores along with
feature-level analysis.

The system is trained on the Enron Spam Dataset and follows a structured
architecture with separate training, backend, and frontend components.

------------------------------------------------------------------------

## Key Features

-   TF-IDF vectorization with unigram and bigram support
-   Custom engineered behavioral features:
    -   Link count
    -   Exclamation count
    -   Uppercase ratio
    -   Digit ratio
    -   Email length
    -   Suspicious keyword count
-   Model comparison across:
    -   Logistic Regression
    -   Random Forest
    -   XGBoost
-   Random Forest selected based on best F1-score
-   FastAPI REST backend
-   Streamlit interactive frontend
-   Probability scoring with risk categorization
-   Feature-level interpretability

------------------------------------------------------------------------

## Model Performance

-   Accuracy: Approximately 99%
-   F1 Score: Approximately 0.987
-   Balanced precision and recall on Enron dataset

------------------------------------------------------------------------

## Project Architecture

User Input (Streamlit UI)\
→ FastAPI Backend\
→ Text Preprocessing and Feature Engineering\
→ Random Forest Model\
→ Prediction, Probability, and Feature Analysis

------------------------------------------------------------------------

## Project Structure

AdvancedSpamDetection/

    training/
        train.py
        combined_data.csv (not included in repository)

    backend/
        main.py
        model.joblib (generated after training)
        vectorizer.joblib (generated after training)
        scaler.joblib (generated after training)

    frontend/
        app.py

    README.md
    .gitignore

------------------------------------------------------------------------

## Dataset Setup

The dataset is not included in this repository due to GitHub file size
limitations.

Download the Enron Spam Dataset (CSV version) from Kaggle:

https://www.kaggle.com/datasets/purusinghvi/email-spam-classification-dataset

After downloading:

1.  Extract the dataset.
2.  Place `combined_data.csv` inside the `training/` folder.

------------------------------------------------------------------------

## Installation

### Install Dependencies

pip install pandas numpy scikit-learn xgboost fastapi uvicorn streamlit
joblib requests

------------------------------------------------------------------------

## Training the Model

Before running the backend, train the model:

cd training python train.py

This will generate:

-   model.joblib
-   vectorizer.joblib
-   scaler.joblib

These files will be created inside the `backend/` directory
automatically.

------------------------------------------------------------------------

## Running the Backend

cd backend uvicorn main:app --reload

Open in browser:

http://127.0.0.1:8000/docs

------------------------------------------------------------------------

## Running the Frontend

cd frontend streamlit run app.py

------------------------------------------------------------------------

## Educational Objectives

This project demonstrates:

-   Natural Language Processing using TF-IDF
-   Feature engineering techniques
-   Model evaluation using F1-score
-   REST API development using FastAPI
-   Frontend-backend integration
-   Explainable machine learning concepts

------------------------------------------------------------------------

## Future Improvements

-   Transformer-based model (BERT)
-   Containerization using Docker
-   Cloud deployment
-   Email file upload support
-   Logging and monitoring integration

------------------------------------------------------------------------

## Author

Developed as a college-level machine learning project using the Python
ecosystem.
