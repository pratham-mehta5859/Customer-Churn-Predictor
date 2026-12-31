# Customer Churn Predictor

An end-to-end Machine Learning project that I developed to predict customer churn in the telecommunications industry using Python, Scikit-learn, and Streamlit.

The application analyzes customer information and estimates the probability of a customer leaving a telecom service provider. It also provides an interactive model performance dashboard.

## 1. Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave helps businesses take proactive retention measures.

I developed this project using the IBM Telco Customer Churn dataset to understand customer behavior, build a classification model, and create an interactive application that predicts whether a customer is likely to churn.

### Project Objectives

- Understand and analyze telecom customer data.
- Perform data cleaning and preprocessing.
- Identify patterns that influence customer churn.
- Train and evaluate machine learning models.
- Optimize the classification threshold.
- Develop an interactive Streamlit application for churn prediction.

## 2. Dataset

**Dataset:** IBM Telco Customer Churn

- Total records: 7,043
- Total original features: 21
- Target variable: `Churn`
- Target classes: Yes / No

The dataset contains customer demographics, subscribed services, contract information, and billing details.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 4. Problems I Faced and How I Solved Them

During the development of this project, I faced several practical challenges. I worked through them during data exploration, model development, evaluation, and application development.

### Problem 1: Incorrect Data Types and Missing Values

While exploring the dataset, I found that the `TotalCharges` column was stored as a string instead of a numerical data type. I also found 11 blank values in this column.

**How I solved it:**

- Converted `TotalCharges` into a numerical column.
- Identified the 11 values that could not be converted.
- Found that these records belonged to customers with zero tenure.
- Replaced the missing values with 0 because these customers had no accumulated charges.

After cleaning, the dataset contained no missing values or duplicate records.

### Problem 2: Imbalanced Target Variable

During exploratory data analysis, I found that the number of customers who did not churn was much higher than the number of customers who churned.

- No Churn: 5,174 customers (73.46%)
- Churn: 1,869 customers (26.54%)

This imbalance made it important to evaluate more than just accuracy. A model could achieve reasonable accuracy while failing to identify a significant number of actual churners.

**How I solved it:**

I evaluated the model using multiple performance metrics, including precision, recall, F1-score, and ROC-AUC. I also focused on improving recall because identifying customers who are likely to leave is an important objective of this project.

### Problem 3: Choosing the Right Classification Threshold

Initially, I used the default classification threshold of 0.50 for Logistic Regression. However, this threshold did not identify enough actual churners.

**How I solved it:**

I experimented with different classification thresholds using out-of-fold predicted probabilities and compared their performance.

I selected a threshold of **0.35** because it improved churn detection while maintaining a reasonable balance between precision and recall.

The change improved recall from 55.88% to 70.59% on the held-out test set.

However, it also increased false-positive predictions. I considered this trade-off while selecting the final threshold.

### Problem 4: Handling Different Types of Features

The dataset contained both numerical and categorical features. Applying the same preprocessing technique to every feature would not have been appropriate.

**How I solved it:**

I created a preprocessing pipeline using Scikit-learn's `ColumnTransformer`.

- Numerical features: Median imputation and StandardScaler.
- Categorical features: Most-frequent imputation and OneHotEncoder.
- Unknown categorical values: Handled using `handle_unknown="ignore"`.

I combined preprocessing and Logistic Regression into a single pipeline so that the same transformations would be applied during both training and prediction.

### Problem 5: Displaying Model Results in Streamlit

After developing the machine learning model, I wanted to make its results accessible through an interactive web application. I also faced UI issues while displaying charts in different Streamlit themes.

**How I solved it:**

- Built an interactive form for entering customer information.
- Added churn probability and risk classification.
- Created a model performance dashboard.
- Used theme-aware styling so chart labels and text remained readable in dark and light modes.
- Added prediction history and input validation.

This helped me turn the trained machine learning model into an application that users can interact with.

## 5. Machine Learning Workflow

1. **Data Exploration:** Analyzed dataset structure, distributions, categorical features, and churn patterns.
2. **Data Cleaning:** Handled missing values, corrected data types, and checked duplicates.
3. **Preprocessing:** Applied numerical and categorical preprocessing using Scikit-learn pipelines.
4. **Train-Test Split:** Divided the dataset into 80% training and 20% testing data using stratified sampling.
5. **Model Training:** Developed and evaluated classification models.
6. **Threshold Optimization:** Selected a classification threshold of 0.35.
7. **Evaluation:** Evaluated the selected model using accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
8. **Model Serialization:** Saved the trained model and evaluation results using Joblib.
9. **Application Development:** Integrated the saved model into a Streamlit application.

## 6. Selected Machine Learning Model

**Logistic Regression**

I selected Logistic Regression as the final model for this project.

The model uses a preprocessing pipeline that handles both numerical and categorical features.

I adjusted the classification threshold from the default 0.50 to 0.35 to improve the identification of customers likely to churn.

A lower threshold increases churn detection (recall), but it can also increase false-positive predictions.

## 7. Model Performance

The following results were obtained on the held-out test dataset using the selected threshold of 0.35.

| Metric | Score |
|---|---:|
| Accuracy | 76.44% |
| Precision | 54.32% |
| Recall | 70.59% |
| F1-Score | 61.40% |
| ROC-AUC | 84.21% |

### Confusion Matrix

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 813 | 222 |
| Actual Churn | 110 | 264 |

The model correctly identified 264 actual churners and missed 110 actual churners.

The ROC-AUC score of 84.21% indicates good ability to distinguish between customers who churn and those who do not.

## 8. Streamlit Application Features

I developed the following features for the interactive application:

- Customer information input form.
- Churn probability prediction.
- High-risk and low-risk classification.
- Model performance dashboard.
- Accuracy, precision, recall, F1-score, and ROC-AUC metrics.
- Confusion matrix visualization and interpretation.
- ROC curve visualization.
- Prediction history.
- Input validation.
- Light and dark theme compatibility.

## 9. Project Structure

```text
Customer-Churn-Predictor/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── model_evaluation.pkl
│
├── notebooks/
│   └── 01_Exploratory_Data_Analysis.ipynb
│
├── src/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/pratham-mehta5859/Customer-Churn-Predictor.git
```

### 2. Navigate to the project directory

```bash
cd Customer-Churn-Predictor
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 11. Model Artifacts

The `models/` directory contains:

- `churn_model.pkl`: Trained Logistic Regression pipeline and selected classification threshold.
- `model_evaluation.pkl`: Evaluation metrics, confusion matrix, and ROC curve data.

## 12. Future Improvements

I would like to improve this project further by:

- Experimenting with additional machine learning algorithms.
- Improving precision while maintaining good churn recall.
- Adding customer segmentation.
- Implementing explainable AI techniques such as SHAP.
- Deploying the application using Streamlit Community Cloud.
- Integrating real-time customer data.

## 13. Author

**Pratham Mehta**

BE – Robotics and Automation Engineering  
Government Engineering College, Gandhinagar

GitHub: [pratham-mehta5859](https://github.com/pratham-mehta5859)

---

*This project was developed as part of my academic learning and practical exploration of Machine Learning, Data Science, and application development.*