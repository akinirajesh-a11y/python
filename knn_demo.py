
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


data = pd.read_csv("/home/workspace/my-project/KNN/student_results_KNN.csv")
print(data.head(10))


x = data[["hours_studied", "attendance"]]
y = data["result"]
print(y.head())

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

print(y_train.shape)
print(y_test.shape)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)
print("scaled_data:\n",x_test_scaled)

model=KNeighborsClassifier()
model.fit(x_train_scaled,y_train)
print("KNN Model trained successfully")

y_pred=model.predict(x_test_scaled)

cm=confusion_matrix(y_test,y_pred)
print("confusion matrix:\n",cm)
print("METRIX REPORT\n",classification_report(y_test,y_pred))