
# Credit Scoring Model 🏦

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Library](https://img.shields.io/badge/Scikit--Learn-F7931E)
![Type](https://img.shields.io/badge/Machine%20Learning-Classification-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview
This project is a **Credit Scoring Model** developed as part of the **CodeAlpha Machine Learning Internship**. The goal is to predict the creditworthiness of individuals based on their financial history, helping financial institutions decide whether to approve or reject a loan application.

The model uses the **German Credit Dataset** and employs a **Random Forest Classifier** to classify applicants into two categories:
* **Good Credit (1):** Likely to repay the loan.
* **Bad Credit (0):** High risk of default.

## 📂 Dataset
The project uses the **German Credit Risk** dataset (Kaggle version).
* **Location:** `data/german_credit_data.csv`
* **Target Variable:** `Risk` (Good vs. Bad).
* **Features:** Age, Sex, Job, Housing, Saving accounts, Checking account, Credit amount, Duration, and Purpose.
* **Data Size:** 1000 entries.

## 🛠️ Technologies Used
* **Python**: Core programming language.
* **Pandas & NumPy**: Data manipulation and numerical operations.
* **Scikit-Learn**: Machine learning pipeline, model training, and evaluation.
* **Matplotlib & Seaborn**: Data visualization (ROC curves, Confusion Matrices).

## ⚙️ Methodology
1. **Data Preprocessing:**
    * Handled missing values in `Saving accounts` and `Checking account` by treating "NA" as a separate category ("unknown").
    * Encoded categorical variables (e.g., `Sex`, `Housing`) using **One-Hot Encoding**.
    * Scaled numerical features using **StandardScaler**.
2. **Model Selection:**
    * Used **Random Forest Classifier** (Ensemble Learning) for its robustness against overfitting.
    * Implemented a `Pipeline` to prevent data leakage during training.
3. **Evaluation:**
    * Optimized for **ROC-AUC** and **F1-Score** to handle class imbalance.

## 📊 Results & Visualizations

### 1. Model Performance
* **ROC-AUC Score:** 0.75
* **Precision (Good Credit):** ~0.80
* **Recall (Good Credit):** ~0.87

### 2. Confusion Matrix
The model correctly identified **122 safe loans** (True Positives) while minimizing false rejections.

![Confusion Matrix](images/confusion_matrix.png)

### 3. ROC Curve
The Area Under the Curve (AUC) of **0.75** demonstrates a strong ability to distinguish between high-risk and low-risk applicants.

![ROC Curve](images/ROC_Curve.png)

### 4. Feature Importance
Analysis reveals that **Credit Amount**, **Age**, and **Duration** are the most critical factors in determining creditworthiness.

## 🚀 How to Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Mr-Abdullah10/CodeAlpha_Tasks.git](https://github.com/Mr-Abdullah10/CodeAlpha_Tasks.git)



2. **Navigate to the Task 1 directory:**
```bash
cd CodeAlpha_Tasks/Task_1_Credit_Scoring_Model

```


3. **Install dependencies:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn

```


4. **Run the script:**
```bash
python main.py

```



## 📬 Contact

* **Developer:** Abdullah Ahsan
* **LinkedIn:** [abdullah-ahsan10](https://www.google.com/search?q=https://www.linkedin.com/in/abdullah-ahsan10)
* **GitHub:** [Mr-Abdullah10](https://github.com/Mr-Abdullah10)

## 📜 License

This project is part of the **CodeAlpha Internship Program**.

