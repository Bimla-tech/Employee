import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
dataset=pd.read_csv(r"D:\dowloads\archive (3)\WA_Fn-UseC_-HR-Employee-Attrition.csv")
print(dataset.head())

print(dataset.head())
print(dataset.info)
print(dataset.describe())
print(dataset.columns)
print(dataset.isnull().sum())
#print(dataset.is_duplicate())
print(dataset.duplicated().sum()
)
print(dataset["Attrition"].value_counts())
sns.countplot(x="Attrition", data=dataset)
plt.title("Employee Attrition Count")
plt.show()


plt.figure(figsize=(8,5))
sns.countplot(x="Department", hue="Attrition", data=dataset)
plt.title("Attrition by Department")
plt.xticks(rotation=20)
plt.show()


sns.histplot(dataset["Age"], kde=True)
plt.title("Age Distribution")
plt.show()


sns.countplot(x="JobSatisfaction", hue="Attrition", data=dataset)
plt.title("Job Satisfaction vs Attrition")
plt.show()

dataset["Attrition"] = dataset["Attrition"].map({"Yes": 1, "No": 0})


le = LabelEncoder()

for col in dataset.select_dtypes(include="object").columns:
    dataset[col] = le.fit_transform(dataset[col])

X = dataset.drop("Attrition", axis=1)
y = dataset["Attrition"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("accuracy is          ")
print(accuracy_score(y_test, y_pred))

confusion_matrix(y_test, y_pred)

print(classification_report(y_test, y_pred))
