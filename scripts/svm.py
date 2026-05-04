import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
# ADJUST FILE PATH IF NEEDED
# Define the 7-dimensional feature vector and target
svm_data = pd.read_csv('cleanedData/data_ready_for_ml.csv')
svm_data = svm_data[svm_data['Max_GL'] > 80] # Filter to focus on top performers (Sheffield GL > 80)
target = 'Max_GL' # The Target Sheffield GL

X = svm_data.drop(columns=[target, 'Sex']) # Features for ML (excluding target and identifier)
y = svm_data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # No shuffling for time series data

test_names = X_test['Name'] # Keep track of names for evaluation later

X_train = X_train.drop(columns=['Name'])
X_test = X_test.drop(columns=['Name'])
# Radial Basis Function (RBF) kernel
svr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svr', SVR(kernel='rbf'))
])

# Hyperparameter Tuning (Finding optimal C and Epsilon)
param_grid = {
    'svr__C': [0.1, 1, 10, 100],        # The penalty for outliers
    'svr__epsilon': [0.5, 1.0, 2.0, 5.0], # The width of the error-free tube
    'svr__gamma': ['scale', 'auto', 0.1, 0.01] # RBF kernel coefficient
}

# Use GridSearch to test all combinations and find the best constrained optimization
grid_search = GridSearchCV(svr_pipeline, param_grid, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
grid_search.fit(X_train, y_train)

# Extract the best model and evaluate
best_svr = grid_search.best_estimator_

# Predict the future GL scores
y_test_pred = best_svr.predict(X_test)

# Evaluate the results
mae = mean_absolute_error(y_test, y_test_pred)

print(f"Optimal Parameters Found: {grid_search.best_params_}")
print(f"Mean Absolute Error (MAE): {mae:.2f} GL Points")

final_model = best_svr.fit(X.drop(columns = 'Name'),y) # Fit the final model on all data for future predictions
all_predictions = final_model.predict(X.drop(columns = 'Name')) # Predict on the entire dataset to see how it ranks the actual test set

# To see how it ranks the actual test set:
results_df = pd.DataFrame({
    'Name': svm_data['Name'],
    'Actual_GL': y,
    'Predicted_GL': all_predictions
}).sort_values(by='Predicted_GL', ascending=False)

results_df.to_csv('./resultdata/svm_predictions.csv', index=False) 

ranking_df = results_df

raw_demo  =pd.read_csv('cleanedData/cleaned_openipfData.csv')[['Name', 'Sex', 'WeightClassKg']]
raw_demo = raw_demo.drop_duplicates(subset='Name') # Ensure unique names
ranking_df = ranking_df.merge(raw_demo, on='Name', how='left')


ranking_df['Predicted_Rank'] = ranking_df.groupby(['Sex', 'WeightClassKg'])['Predicted_GL'].rank(method='min', ascending=False)
ranking_df['Actual_Rank'] = ranking_df.groupby(['Sex', 'WeightClassKg'])['Actual_GL'].rank(method='min', ascending=False)
predicted_champions = ranking_df[ranking_df['Predicted_Rank'] == 1.0].sort_values(by='Predicted_GL', ascending=False)

print("Weight Class Champions Predicted by SVM: ")
print(predicted_champions[['Name', 'Sex', 'WeightClassKg', 'Predicted_GL', 'Actual_Rank']].head(15).to_string(index=False))

ranking_df.to_csv('./resultdata/svm_ranking.csv', index=False)
print("\nTop 10 Sheffield Predictions:")
print(results_df.head(10))

sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 8))

errors = np.abs(y_test.values - y_test_pred)


plt.scatter(y_test, y_test_pred, c=errors, cmap='viridis', alpha=0.7, edgecolors='w', s=80)
cbar = plt.colorbar()
cbar.set_label('Absolute Error (GL Points)', rotation=270, labelpad=15)
min_val = min(y_test.min(), y_test_pred.min()) - 5
max_val = max(y_test.max(), y_test_pred.max()) + 5

plt.plot([min_val, max_val], [min_val, max_val], color='#e74c3c', linestyle='--', linewidth=2, label='Perfect Prediction')

plt.title('Support Vector Regressor (9 Features): Actual vs. Predicted GL', fontsize=16, fontweight='bold')
plt.xlabel('Actual Sheffield GL Points', fontsize=14)
plt.ylabel('Predicted Sheffield GL Points', fontsize=14)
plt.legend(fontsize=12)

plt.text(min_val + 2, max_val - 5, f'MAE: {mae:.2f} GL Points', 
         fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

plt.tight_layout()
plt.show()

#Plot for podium finishers

podium_df = ranking_df[ranking_df['Actual_Rank'] <= 3.0].copy()


rank_mapping = {1.0: '1st Place (Gold)', 2.0: '2nd Place (Silver)', 3.0: '3rd Place (Bronze)'}
podium_df['Medal'] = podium_df['Actual_Rank'].map(rank_mapping)

medal_colors = {
    '1st Place (Gold)': '#FFD700',   # Classic Gold
    '2nd Place (Silver)': '#C0C0C0', # Classic Silver
    '3rd Place (Bronze)': '#CD7F32'  # Classic Bronze
}

sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 8))
podium_df = podium_df.sort_values(by='Actual_Rank', ascending=False)
sns.scatterplot(
    data=podium_df, 
    x='Actual_GL', 
    y='Predicted_GL', 
    hue='Medal', 
    palette=medal_colors,
    edgecolor='black', 
    s=100,             
    alpha=0.9
)

min_val = podium_df['Actual_GL'].min() - 5
max_val = podium_df['Actual_GL'].max() + 5
plt.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--', linewidth=2, label='Perfect Prediction (y=x)')

plt.title('SVM Predictions: The Podium Finishers', fontsize=16, fontweight='bold')
plt.xlabel('Actual Sheffield GL Points', fontsize=14)
plt.ylabel('Predicted Sheffield GL Points', fontsize=14)

plt.legend(title='Actual Placement', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)

plt.tight_layout()
plt.show()

#Heat Map for podium finishers
top3_only = ranking_df[(ranking_df['Actual_Rank'] <= 3) & (ranking_df['Predicted_Rank'] <= 3)]
cm = confusion_matrix(top3_only['Actual_Rank'], top3_only['Predicted_Rank'], labels=[1, 2, 3])

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['1st', '2nd', '3rd'], 
            yticklabels=['1st', '2nd', '3rd'])
plt.title('Podium Accuracy: Actual vs. Predicted Rank')
plt.xlabel('Predicted Rank')
plt.ylabel('Actual Rank')
plt.tight_layout()
plt.show()