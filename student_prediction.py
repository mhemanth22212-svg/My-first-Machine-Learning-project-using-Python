
# Student Marks Prediction using Machine Learning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Create dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    'Marks': [20, 25, 35, 40, 50, 60, 65, 75, 85, 95, 100]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# Step 2: Separate input and output
X = df[['Hours']]
y = df['Marks']

# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create Linear Regression model
model = LinearRegression()

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

print("\nActual Marks:", list(y_test))
print("Predicted Marks:", y_pred.round(2))

# Step 7: Evaluate model
mae = mean_absolute_error(y_test, y_pred)
accuracy = r2_score(y_test, y_pred)

print("\nMean Absolute Error:", round(mae, 2))
print("R2 Score:", round(accuracy, 2))

# Step 8: Predict marks for new study hours
hours = float(input("\nEnter study hours: "))

prediction = model.predict(pd.DataFrame({'Hours': [hours]}))

print("Predicted Marks:", round(prediction[0], 2))

# Step 9: Visualize results
plt.scatter(X, y, color='blue', label='Actual Marks')

plt.plot(
    X,
    model.predict(X),
    color='red',
    label='Prediction Line'
)
#lables are shown

plt.xlabel("Study Hours")
plt.ylabel("Student Marks")
plt.title("Student Marks Prediction")

plt.legend()
plt.grid(True)
plt.show()
