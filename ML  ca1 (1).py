# =============================================================
# Breast Cancer Classification using Supervised Learning
# Dataset: Breast Cancer Wisconsin (Diagnostic)
# =============================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

plt.style.use("seaborn-v0_8")
sns.set(style="whitegrid")



# ==============================
# 2. Load the Dataset 
df = pd.read_csv("C:/Users/ar/Downloads/breast_cancer_dataset.csv")

print("Shape of dataset:", df.shape)
print("\n The Missing Values:\n", df.isnull().sum())
print("\nClass Distribution\n",df["target"].value_counts())


# ==============================
# 3. Defining the Features and Target

x = df.drop("target",axis=1)
y= df["target"]


# ==============================
# 4. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)


# ==============================
# 5. FEATURE SCALING
scalar= StandardScaler()
X_train_scaled = scalar.fit_transform(X_train)
X_test_scaled = scalar.transform(X_test)
X_scaled =scalar.fit_transform(x)


#Implement the model and check performnace
# ==============================
# 6. LOGISTIC REGRESSION first model
lr = LogisticRegression(max_iter=5000)
lr.fit (X_train_scaled, y_train)
y_pred_lr= lr.predict(X_test_scaled)


# ==============================
# 7. RANDOM FOREST second model
rf= RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf= rf.predict(X_test)


# ==============================
# 8. SUPPORT VECTOR MACHINE Third Model

svm= SVC(probability=True)
svm.fit(X_train_scaled, y_train)
y_pred_svm =svm.predict(X_test_scaled)



# ==============================
# 9. Perform Cross validation verification for the models
cv_lr = cross_val_score(lr, X_scaled, y, cv=5)
cv_rf= cross_val_score(rf, x, y, cv=5)
cv_svm =cross_val_score(svm, X_scaled, y, cv=5)


# ==============================
# 10. PRINT RESULTS
# ==============================

print("\n==================Check Model Performance =======================")
print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Cross-Val:", cv_lr.mean())

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("The Cross_Validation Score:", cv_rf.mean())

print("\nSV, The accuracy of SVM:", accuracy_score(y_test, y_pred_svm))
print("The Score for Cross-Val:", cv_svm.mean())



# ==============================
# 11. The Chart for Accuracy Comparison 


model_names = ["Logistic Regression Model", "Random Forest model", "SVM"]
accuracies = [
    accuracy_score(y_test, y_pred_lr),
    accuracy_score(y_test, y_pred_rf),
    accuracy_score(y_test, y_pred_svm)
]

plt.figure(figsize=(8,5))
sns.barplot(x=model_names, y=accuracies)
plt.ylim(0.9,1.0)
plt.title("Compare the model accuracy")
plt.ylabel("Accuracy Score")
plt.show()


# ==============================
# 12. Chart for Cross- Validation 
cv_scores=[
    cv_lr.mean(),
    cv_rf.mean(),
    cv_svm.mean()

]

plt.figure(figsize=(10,5))
sns.barplot(x=model_names, y=cv_scores)
plt.ylim(0.8, 1.0)
plt.title("Comparing the Cross- Validation Accuracy")
plt.ylabel("CV Accuracy")
plt.xticks(rotation=22)
plt.show()



# ==============================
# 13. CONFUSION MATRIX 
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred_lr),
            annot=True,
            fmt='d',
            cmap='Blues')
plt.title("The Confusion Matrix for the Logistic Regression Model")
plt.xlabel("Predicted ")
plt.ylabel("Actual")
plt.show()


# ==============================
# 14. Use Receiver Operating Characteristic Curve(ROC) for Classification

plt.figure(figsize=(8,6))

fpr_lr, tpr_lr, _ = roc_curve(y_test, lr.predict_proba(X_test_scaled)[:,1])
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm.predict_proba(X_test_scaled)[:,1])

plt.plot(fpr_lr, tpr_lr,
         label="The Logistic Regression (AUC= %.2f)"%
         roc_auc_score(y_test, lr.predict_proba(X_test_scaled)[:,1]))

plt.plot(fpr_svm, tpr_svm,
         label="SVM (AUC= %.2f)" %
         roc_auc_score(y_test, svm.predict_proba(X_test_scaled)[:,1]))

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("The false Positive Rate")
plt.ylabel("The True Positive Rate")
plt.title("Comparison using ROC Curve ")
plt.legend()
plt.show()


# ==============================
# 15. FEATURE Selection/Extraction using Random Forest 
importances= rf.feature_importances_
feature_names = x.columns
indices = np.argsort(importances)[::-1][:10]

plt.figure(figsize=(8,6))
sns.barplot(x=importances[indices], y=feature_names[indices])
plt.title("extrating 10 features for random forest(Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()


print("\nAll steps follow and program completed successfully.")