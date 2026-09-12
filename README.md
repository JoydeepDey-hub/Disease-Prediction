# 🩺 Disease Prediction System using Machine Learning

A machine learning-based **symptom-driven disease prediction system** that analyzes user-provided symptoms and predicts a possible disease using multiple classification algorithms.

The project uses **Python, Pandas, Scikit-learn, Matplotlib, Seaborn, and imbalanced-learn** to perform data preprocessing, class balancing, model training, evaluation, and ensemble-based prediction.

> **Note:** This project was developed **for learning and practice purposes** to understand machine learning classification, data preprocessing, class imbalance handling, model evaluation, and ensemble prediction. It is **not a medical diagnostic tool** and should not be used for real-world medical decisions.

---

## 📌 Project Overview

The objective of this project is to build a machine learning system that can predict a possible disease from a set of symptoms provided by the user.

The system uses an improved disease dataset containing **2,000 records** and symptom-based features. The dataset includes symptoms such as:

* Fever
* Headache
* Nausea
* Vomiting
* Fatigue
* Joint Pain
* Skin Rash
* Cough
* Weight Loss
* Yellow Eyes

The final disease prediction is generated using the predictions of three different machine learning classifiers:

* Support Vector Machine
* Gaussian Naive Bayes
* Random Forest

A **majority-voting approach** is then used to determine the final prediction.

---

## ✨ Key Features

### 🧹 Data Preprocessing

The project performs several preprocessing operations before model training:

* Loads the disease dataset using Pandas.
* Encodes the target disease labels using `LabelEncoder`.
* Encodes the `gender` feature when present.
* Handles missing values by filling them with `0`.
* Separates input features and target labels.

The preprocessing pipeline is implemented directly in `Disease_Prediction.py`.

---

### ⚖️ Class Imbalance Handling

Disease datasets can contain unequal numbers of samples across different disease classes.

To address this, the project uses:

```text
RandomOverSampler
```

from `imbalanced-learn`.

The minority classes are oversampled so that the classifiers receive a more balanced training dataset.

The project also visualizes the disease distribution before resampling and prints the resulting class distribution after resampling.

---

## 🤖 Machine Learning Models

The project compares three classification algorithms.

### 1. Support Vector Machine

The project uses `SVC` from Scikit-learn to classify diseases based on the symptom features.

```text
SVC()
```

---

### 2. Gaussian Naive Bayes

Gaussian Naive Bayes is used as a probabilistic classification approach.

```text
GaussianNB()
```

---

### 3. Random Forest

A Random Forest classifier is used to combine multiple decision trees for disease classification.

```text
RandomForestClassifier()
```

These three models are evaluated using the same resampled dataset.

---

## 🗳️ Ensemble Prediction

Instead of relying on only one classifier, the project combines the predictions from all three models.

The individual predictions are:

```text
SVM Prediction
       +
Gaussian NB Prediction
       +
Random Forest Prediction
       ↓
Majority Voting
       ↓
Final Disease Prediction
```

The Python implementation uses the `mode()` function to select the disease predicted by the majority of the three models.

This provides a simple example of **ensemble learning**.

---

## 📊 Model Evaluation

The project evaluates the classifiers using **5-fold Stratified Cross-Validation**.

The configuration is:

```text
StratifiedKFold
n_splits = 5
shuffle = True
random_state = 42
```

The primary cross-validation metric used is:

```text
Accuracy
```

For each model, the project calculates:

* Individual fold accuracy scores
* Mean cross-validation accuracy

The models are also evaluated using:

* Confusion matrices
* Training-set accuracy

The evaluation pipeline is implemented in `Disease_Prediction.py`.

---

## 📈 Visualization

The project uses **Matplotlib** and **Seaborn** for visualization.

Current visualizations include:

### Disease Distribution

A count plot is generated to visualize the distribution of disease classes before oversampling.

### Confusion Matrices

Separate confusion matrices are generated for:

* SVM
* Gaussian Naive Bayes
* Random Forest
* Combined ensemble model

These visualizations help understand how the classifiers perform across different disease classes.

---

## 🔮 Prediction System

After training the models, the project provides a simple command-line prediction interface.

The user is first shown a list of supported symptoms:

```text
fever
headache
nausea
vomiting
fatigue
joint_pain
skin_rash
cough
weight_loss
yellow_eyes
```

The user enters the number of symptoms and then enters each symptom.

The system converts the selected symptoms into a feature vector and passes it through all three trained classifiers.

The final prediction is generated using majority voting.

---

## 🔄 Project Workflow

```text
                 Disease Dataset
                       │
                       ▼
                Data Loading
                       │
                       ▼
              Data Preprocessing
                       │
                       ▼
               Label Encoding
                       │
                       ▼
             Handle Missing Values
                       │
                       ▼
              Class Distribution
                       │
                       ▼
            Random Oversampling
                       │
                       ▼
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
       SVM        Gaussian NB    Random Forest
        │              │              │
        └──────────────┼──────────────┘
                       ▼
             Model Evaluation
                       │
                       ▼
              Individual Predictions
                       │
                       ▼
                Majority Voting
                       │
                       ▼
             Final Disease Prediction
```

---

## 📂 Repository Structure

```text
Disease-Prediction/
│
├── Disease_Prediction.py
│   └── Data preprocessing,
│       model training, evaluation
│       and prediction logic
│
├── improved_disease_dataset.csv
│   └── Symptom-based disease dataset
│
└── README.md
    └── Project documentation
```

The repository currently contains the main Python implementation and the improved disease dataset.

---

## 📊 Dataset

The dataset is stored in:

```text
improved_disease_dataset.csv
```

It contains **2,001 CSV lines**, corresponding to **2,000 data records plus the header**.

### Input Features

The current dataset includes symptom-based features such as:

| Feature       | Description                       |
| ------------- | --------------------------------- |
| `fever`       | Indicates presence of fever       |
| `headache`    | Indicates presence of headache    |
| `nausea`      | Indicates presence of nausea      |
| `vomiting`    | Indicates presence of vomiting    |
| `fatigue`     | Indicates presence of fatigue     |
| `joint_pain`  | Indicates presence of joint pain  |
| `skin_rash`   | Indicates presence of skin rash   |
| `cough`       | Indicates presence of cough       |
| `weight_loss` | Indicates presence of weight loss |
| `yellow_eyes` | Indicates presence of yellow eyes |

The final column is:

```text
disease
```

which represents the target class.

---

## 🛠️ Technologies Used

| Technology           | Purpose                                    |
| -------------------- | ------------------------------------------ |
| **Python**           | Core programming language                  |
| **Pandas**           | Dataset loading and manipulation           |
| **Scikit-learn**     | Machine learning algorithms and evaluation |
| **imbalanced-learn** | Random oversampling                        |
| **Matplotlib**       | Data visualization                         |
| **Seaborn**          | Statistical visualization                  |
| **NumPy**            | Numerical data handling                    |

### Machine Learning Techniques

* Label Encoding
* Random Oversampling
* Stratified K-Fold Cross-Validation
* Support Vector Machine
* Gaussian Naive Bayes
* Random Forest
* Majority Voting Ensemble
* Confusion Matrix
* Accuracy Evaluation

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/JoydeepDey-hub/Disease-Prediction.git
```

### 2. Navigate to the Project

```bash
cd Disease-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv disease-env
```

Activate it on Windows:

```bash
disease-env\Scripts\activate
```

On Linux/macOS:

```bash
source disease-env/bin/activate
```

### 4. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

---

## ▶️ Running the Project

Run the Python program:

```bash
python Disease_Prediction.py
```

The program will:

1. Load the dataset.
2. Encode the disease labels.
3. Display disease distribution.
4. Balance the dataset using Random Oversampling.
5. Encode categorical data where required.
6. Handle missing values.
7. Evaluate SVM, Gaussian Naive Bayes, and Random Forest.
8. Generate confusion matrices.
9. Train the classifiers.
10. Ask the user to enter symptoms.
11. Generate predictions from all three classifiers.
12. Use majority voting to produce the final prediction.

---

## 🧪 Example Usage

When the program starts, it asks:

```text
Enter the number of symptoms you have from the following symptoms:
fever
headache
nausea
vomiting
fatigue
joint_pain
skin_rash
cough
weight_loss
yellow_eyes:
```

The user can then enter the symptoms in the expected format.

The system produces a result similar to:

```text
According to your symptoms, you have: <predicted disease>
```

The prediction is generated from the ensemble of the three trained classifiers.

---

## 🧠 Why Multiple Models?

Using multiple algorithms provides an opportunity to compare different machine learning approaches on the same classification problem.

```text
                  Input Symptoms
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
         SVM       Gaussian NB   Random Forest
          │            │            │
          ▼            ▼            ▼
       Disease      Disease      Disease
       Prediction   Prediction   Prediction
          │            │            │
          └────────────┼────────────┘
                       ▼
                 Majority Vote
                       │
                       ▼
                Final Prediction
```

This project therefore demonstrates the basic concept of combining multiple classifiers into an **ensemble prediction system**.

---

## 🎯 Project Objectives

The primary objectives of this project were to:

* Understand supervised machine learning classification.
* Work with a symptom-based medical dataset.
* Perform basic data preprocessing.
* Handle class imbalance using Random Oversampling.
* Compare different classification algorithms.
* Use cross-validation for model evaluation.
* Generate confusion matrices.
* Build an ensemble prediction mechanism.
* Create a simple command-line prediction system.
* Gain practical experience with Scikit-learn.

---

## 📚 Learning Outcomes

This project helped develop practical understanding of:

* Data preprocessing
* Exploratory data analysis
* Label encoding
* Handling missing values
* Class imbalance
* Random Oversampling
* Support Vector Machines
* Gaussian Naive Bayes
* Random Forest
* Cross-validation
* Stratified K-Fold
* Confusion matrices
* Ensemble learning
* Majority voting
* Classification evaluation
* User-input-based ML inference

---

## ⚠️ Limitations

This project is a **learning and practice implementation**, not a production healthcare application.

Current limitations include:

* The dataset is relatively small.
* The model relies only on the available symptom features.
* It does not use laboratory results, medical history, imaging, or other clinical information.
* It does not provide probability estimates or calibrated confidence.
* The command-line interface is basic.
* There is no web or mobile interface.
* There is no database integration.
* The trained models are not persisted to separate model files.
* The system does not use real-time medical data.
* The model's predictions have not been clinically validated.

---

## 🔮 Future Improvements

Possible improvements include:

* [ ] Add a larger and more diverse medical dataset.
* [ ] Add additional patient information and clinical features.
* [ ] Improve feature engineering.
* [ ] Compare additional classification algorithms.
* [ ] Perform systematic hyperparameter tuning.
* [ ] Add precision, recall, F1-score and ROC-AUC evaluation.
* [ ] Generate normalized confusion matrices.
* [ ] Save trained models using Joblib or Pickle.
* [ ] Build a Flask/FastAPI backend.
* [ ] Create a web-based user interface.
* [ ] Add input validation.
* [ ] Add prediction probability/confidence information.
* [ ] Deploy the application for educational demonstration.
* [ ] Add explainability techniques such as feature importance or SHAP.

---

## 🎓 Educational Purpose

This project was developed **only for educational and practice purposes**.

The main goal was to understand how a machine learning classification pipeline can be developed from raw symptom data through preprocessing, class balancing, model training, evaluation, and final prediction.

The project demonstrates the complete basic workflow:

```text
Dataset
   ↓
Preprocessing
   ↓
Class Balancing
   ↓
Model Training
   ↓
Cross-Validation
   ↓
Model Evaluation
   ↓
Ensemble Prediction
   ↓
User Input
   ↓
Disease Prediction
```

---

## ⚕️ Medical Disclaimer

**This project is not a medical diagnostic system.**

The predictions generated by this program are based solely on a machine learning model trained on the provided dataset. They should **not** be used to diagnose, treat, or prevent any medical condition.

If you have health concerns or symptoms, consult a qualified healthcare professional.

---

## 👨‍💻 Author

**Joydeep Dey**

B.Tech — Computer Science & Engineering
Artificial Intelligence & Machine Learning

GitHub:
https://github.com/JoydeepDey-hub

---

## ⭐ Project Purpose

This project was built as part of my learning journey in **Machine Learning and Artificial Intelligence**, with a focus on understanding classification algorithms, data preprocessing, class imbalance, model evaluation, and ensemble learning.

**Built for learning. Built for practice. Built with Python & Machine Learning. 🩺🤖**
