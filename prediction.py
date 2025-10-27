# importing required libraries
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

heart = pd.read_csv("heart_cleveland_upload.csv")
 
heart_df = heart.copy()

 
if 'condition' in heart_df.columns:
    heart_df = heart_df.rename(columns={'condition': 'target'})

print(heart_df.head())

 
X = heart_df.drop(columns='target')
y = heart_df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=20, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

 
print("Model Score:", model.score(X_test_scaled, y_test))
print('Classification Report\n', classification_report(y_test, y_pred))
print('Accuracy: {}%\n'.format(round((accuracy_score(y_test, y_pred) * 100), 2)))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)


filename = 'heart-disease-prediction-model.pkl'
pickle.dump(model, open(filename, 'wb'))

print(f" Model saved as {filename}")
