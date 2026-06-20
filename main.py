# ==========================================
# TASK 1: Predict Restaurant Ratings
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------------------
# Load Dataset
# ------------------------------------------
df = pd.read_csv("Dataset.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# ------------------------------------------
# Handle Missing Values
# ------------------------------------------

# Fill numerical missing values with median
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical missing values with mode
for col in df.select_dtypes(include=['object']).columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# ------------------------------------------
# Remove unnecessary columns
# ------------------------------------------

drop_columns = [
    'Restaurant ID',
    'Restaurant Name',
    'Address',
    'Locality',
    'Locality Verbose',
    'Longitude',
    'Latitude'
]

for col in drop_columns:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# ------------------------------------------
# Encode Categorical Variables
# ------------------------------------------

label_encoder = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = label_encoder.fit_transform(df[col])

# ------------------------------------------
# Define Features and Target
# ------------------------------------------

X = df.drop('Aggregate rating', axis=1)
y = df['Aggregate rating']

# ------------------------------------------
# Train-Test Split
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# LINEAR REGRESSION
# ==========================================

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# Evaluation

lr_mse = mean_squared_error(y_test, lr_predictions)
lr_rmse = np.sqrt(lr_mse)
lr_r2 = r2_score(y_test, lr_predictions)

print("\n========== Linear Regression ==========")
print("MSE :", lr_mse)
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

# ==========================================
# DECISION TREE REGRESSION
# ==========================================

dt_model = DecisionTreeRegressor(
    random_state=42,
    max_depth=8
)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

# Evaluation

dt_mse = mean_squared_error(y_test, dt_predictions)
dt_rmse = np.sqrt(dt_mse)
dt_r2 = r2_score(y_test, dt_predictions)

print("\n========== Decision Tree Regression ==========")
print("MSE :", dt_mse)
print("RMSE:", dt_rmse)
print("R2 Score:", dt_r2)

# ==========================================
# Feature Importance
# ==========================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n========== Feature Importance ==========")
print(importance)

# ==========================================
# Compare Models
# ==========================================

print("\n========== Model Comparison ==========")

comparison = pd.DataFrame({
    'Model':['Linear Regression','Decision Tree'],
    'MSE':[lr_mse,dt_mse],
    'RMSE':[lr_rmse,dt_rmse],
    'R2 Score':[lr_r2,dt_r2]
})

print(comparison)

# ==========================================
# Prediction Example
# ==========================================

sample_prediction = dt_model.predict([X_test.iloc[0]])

print("\nActual Rating :", y_test.iloc[0])
print("Predicted Rating :", sample_prediction[0])