# Diabetic Prediction System

A Machine Learning project developed during my internship at Naviotech Solution Pvt. Ltd. This application uses a Logistic Regression classifier to predict diabetes based on medical diagnostic measurements.

## Live Application

[Try the Diabetic Prediction System](https://diabetes-project-ruddy.vercel.app)

## Application Preview

![Diabetic Prediction System](screenshots/diabetes-app.webp)

## Dataset

The project uses the Pima Indians Diabetes Dataset from Kaggle.

**Dataset Details:**
* 768 records
* 8 input features
* Binary classification target

**Features include:**
* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit learn
* Flask
* Logistic Regression

## Model Development

* Used Logistic Regression for binary classification.
* Applied StandardScaler for feature scaling.
* Split the dataset into 80% training and 20% testing data.
* Used 5 fold stratified cross validation.
* Evaluated the model using accuracy, precision, recall and F1 score.

## Project Structure

```text
diabetes_project/
    ml/
        diabetes.csv
        train.py
        save_model.py
        results.json
    backend/
        app.py
        requirements.txt
        model.joblib
        scaler.joblib
        feature_order.joblib
    frontend/
        index.html
    screenshots/
        diabetes-app.webp
    README.md
```

## Run Locally

Install the required dependencies:

```bash
cd ml
python train.py
python save_model.py

cd ../backend
pip install -r requirements.txt
python app.py
```

Open `frontend/index.html` in your browser and configure the API URL if required.

## Deployment

**Frontend:** [Live Application](https://diabetes-project-ruddy.vercel.app)

**Backend:** [Render API](https://diabetes-prediction-api-hcj6.onrender.com)

## Author

Sristi Thakur
