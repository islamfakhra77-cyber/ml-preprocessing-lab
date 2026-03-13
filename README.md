
# Bank Customer Churn Prediction - Data Preprocessing

## Project Overview
This project performs data preprocessing for bank customer churn prediction. The goal is to prepare the data for machine learning models by handling feature selection, encoding, and data splitting.

## Dataset
The dataset contains information about bank customers including:
- customer_id
- credit_score
- country
- gender
- age
- tenure
- balance
- products_number
- credit_card
- active_member
- estimated_salary
- churn (target variable: 1 = churned, 0 = stayed)

## Preprocessing Steps Performed

### 1. Feature Selection
- Generated correlation heatmap
- Analyzed correlation with target variable 'churn'
- Removed redundant features (customer_id)

### 2. Handled Imbalanced Data
- Checked class distribution
- Implemented upsampling function
- Implemented downsampling function (challenge)

### 3. Encoded Categorical Variables
- Applied one-hot encoding to 'country' and 'gender'
- Used drop_first=True to avoid dummy variable trap

### 4. Data Splitting
- Split data into Train (60%), Validation (20%), and Test (20%)
- Maintained class distribution across splits

## Project Structure
- ML_Preprocessing_Lab/
  - dataset/
    - Bank Customer Churn Prediction.csv
  - notebooks/
    - preprocessing_lab.ipynb
  - scripts/
    - preprocessing.py
  - README.md

## How to Run
1. Install required libraries:
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

2. Run the Jupyter notebook:
   jupyter notebook notebooks/preprocessing_lab.ipynb

3. Or use the Python script:
   python scripts/preprocessing.py

## Results
- Final feature set: 11 features
- Training samples: 6000
- Validation samples: 2000
- Test samples: 2000

## Author
[Your Name]

## Date
March 2026
