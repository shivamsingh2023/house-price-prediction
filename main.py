import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import pickle

# Load dataset
data = pd.read_csv("data.csv")

# Features and target
X = data[['area', 'bedrooms', 'bathrooms']]
y = data['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("MSE:", metrics.mean_squared_error(y_test, y_pred))
print("R2 Score:", metrics.r2_score(y_test, y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Test prediction
sample = [[1600, 3, 2]]
predicted_price = model.predict(sample)
print("Predicted Price:", predicted_price)