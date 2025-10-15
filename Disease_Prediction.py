import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import RandomOverSampler

#Data Preprocessing
data=pd.read_csv("improved_disease_dataset.csv")
encoder=LabelEncoder()
data["disease"]=encoder.fit_transform(data["disease"])

X=data.iloc[:,:-1]
Y=data.iloc[:,-1]

plt.figure(figsize=(12,8))
sns.countplot(x=Y)
plt.xticks(rotation=90)
plt.title("Distribution of Diseases before Resampling")
plt.show()

ros=RandomOverSampler(random_state=42)
X_resampled,Y_resampled=ros.fit_resample(X,Y)
print("Resampled Class Distribution:\n",pd.Series(Y_resampled).value_counts())

if "gender" in X_resampled.columns:
    le=LabelEncoder()
    X_resampled["gender"]=le.fit_transform(X_resampled["gender"])
X_resampled=X_resampled.fillna(0)
if len(Y_resampled.shape)>1:
    Y_resampled=Y_resampled.values.ravel()

#Model Evaluation
from sklearn.model_selection import train_test_split, cross_val_score,StratifiedKFold
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

cv_scoring="accuracy"
stratified_kfold=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

models={
    "SuportVector":SVC(),
    "GaussianNaiveBayes":GaussianNB(),
    "RandomForest":RandomForestClassifier()
}
for model_name,model in models.items():
    try:
        Scores=cross_val_score(model,X_resampled,Y_resampled,cv=stratified_kfold,scoring=cv_scoring,n_jobs=-1,error_score="raise")
        print(f"Model Name:{model_name}")
        print(f"Accuracy Scores:{Scores}")
        print(f"Mean Accuracy:{Scores.mean():.4f}")
    except Exception as e:
        print(f"Model:{model_name} failed with an error:")
        print(e)

#Model training
#Suuport Vecctor Classifier
SVM=SVC()
SVM.fit(X_resampled,Y_resampled)
svm_prediction=SVM.predict(X_resampled)
cf_matrix_svm=confusion_matrix(Y_resampled,svm_prediction)
plt.figure(figsize=(12,8))
sns.heatmap(cf_matrix_svm,annot=True,fmt="d")
plt.title("Confusion Matrix of SVM Classifier")
plt.show()
print(f"Accuracy Score of SVM after training:{accuracy_score(Y_resampled,svm_prediction)*100:.2f}%")

#Gaussian Naive Bayes
Naive_Bayes=GaussianNB()
Naive_Bayes.fit(X_resampled,Y_resampled)
NB_pred=Naive_Bayes.predict(X_resampled)
cf_matrix_nb=confusion_matrix(Y_resampled,NB_pred)
plt.figure(figsize=(12,8))
sns.heatmap(cf_matrix_nb,annot=True,fmt="d")
plt.title("Confusion Matrix of Gaussian Naive Bayes Classifier")
plt.show()
print(f"Accracy Score of Gaussian Naive Bayes after training:{accuracy_score(Y_resampled,NB_pred)*100:.2f}%")

#Random Forest Classifier
Random_Forest=RandomForestClassifier()
Random_Forest.fit(X_resampled,Y_resampled)
Random_Forest_pred=Random_Forest.predict(X_resampled)
cf_matrix_Random_Forest=confusion_matrix(Y_resampled,NB_pred)
plt.figure(figsize=(12,8))
sns.heatmap(cf_matrix_Random_Forest,annot=True,fmt="d")
plt.title("Confusion Matrix of Random Forest Classifier")
plt.show()
print(f"Accracy Score of Random Forest Classifier after training:{accuracy_score(Y_resampled,Random_Forest_pred)*100:.2f}%")

#Combine Predictions
from statistics import mode
Final_pred=[mode([i,j,k]) for i,j,k in zip(svm_prediction,NB_pred,Random_Forest_pred)]
cf_matrix_combined=confusion_matrix(Y_resampled,Final_pred)
plt.figure(figsize=(12,8))
sns.heatmap(cf_matrix_combined,annot=True,fmt="d")
plt.title("Confusion Matrix of Combined Model")
plt.show()
print(f"Accuracy Score of the Combined Model:{accuracy_score(Y_resampled,Final_pred)*100:.2f}%")

#Prediction Function
import numpy as np

symptoms=X.columns.values
symptom_index={symptom:idx for idx,symptom in enumerate(symptoms)}

def predict_disease(input_symptoms):
    #input_symptoms=input_symptoms.split(",")
    input_data=[0]*len(symptoms)
    for symptom in input_symptoms:
        if symptom in symptom_index:
            input_data[symptom_index[symptom]]=1
    input_data=pd.DataFrame([input_data], columns=X.columns)
    RandomForest_pred=encoder.classes_[Random_Forest.predict(input_data)[0]]
    GaussianNB_pred=encoder.classes_[Naive_Bayes.predict(input_data)[0]]
    SVM_pred=encoder.classes_[SVM.predict(input_data)[0]]

    final_pred=mode([RandomForest_pred,GaussianNB_pred,SVM_pred])
    return final_pred

n=int(input("Enter the number of symptoms you have from the following symptoms:\nfever\nheadache\nnausea\nvomiting\nfatigue\njoint_pain\nskin_rash\ncough\nweight_loss\nyellow_eyes:"))
Symptoms=[]
print("Enter the symptoms you have from the above in the same format:")
for i in range (0,n):
    symp=input()
    Symptoms.append(symp)
print(f"According to your synptoms,you have:{predict_disease(Symptoms)}")