import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

#ADJUST FILE PATH IF NEEDED
data = pd.read_csv('cleanedData/data_ready_for_ml.csv')
data = data[data['Max_GL'] > 0] # Filter out outliers
target = 'Max_GL' # The Target Sheffield GL
X = data.drop(columns=['Name', target, 'Sex']) # Features for ML (excluding identifiers and target)
y = data[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lin_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('linreg', LinearRegression())
])
lin_pipeline.fit(X_train, y_train)
y_test_pred = lin_pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
print(f"Mean Absolute Error (MAE): {mae:.2f} GL Points")

final_model = lin_pipeline.fit(X,y) 
all_predictions = final_model.predict(X)
results_df = pd.DataFrame({
    'Name': data['Name'],
    'Actual_GL': y,
    'Predicted_GL': all_predictions
}).sort_values(by='Predicted_GL', ascending=False)
print("\nTop 10 Sheffield Predictions:")
print(results_df.head(10))

results_df.to_csv('./resultdata/linreg_predictions.csv', index=False)

# Plot actual vs predicted values for the final linear regression model
errors = np.abs(y_test.values - y_test_pred)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(y_test, y_test_pred, c=errors, cmap='viridis', alpha=0.7, edgecolors='w', s=80)
cbar = plt.colorbar(scatter)
cbar.set_label('Absolute Error (GL Points)', rotation=270, labelpad=15)
min_val = min(y_test.min(), y_test_pred.min()) - 5
max_val = max(y_test.max(), y_test_pred.max()) + 5

plt.plot([min_val, max_val], [min_val, max_val], color='#e74c3c', linestyle='--', linewidth=2, label='Perfect Prediction')

plt.title('Linear Regression: Actual vs. Predicted GL', fontsize=12, fontweight='bold')
plt.xlabel('Actual GL Points', fontsize=12)
plt.ylabel('Predicted GL Points', fontsize=12)
plt.legend(fontsize=12)

plt.text(min_val + 2, max_val - 5, f'MAE: {mae:.2f} GL Points', fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

plt.tight_layout()
plt.show()


