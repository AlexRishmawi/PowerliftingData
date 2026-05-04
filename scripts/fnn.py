import pandas as pd
import numpy as np
import torch as torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# ADJUST FILE PATH IF NEEDED
X_Raw = pd.read_csv('cleanedData/data_ready_for_ml.csv')
X_Raw = X_Raw[X_Raw['Max_GL'] > 0] 
target = 'Max_GL' # The Target Sheffield GL
X = X_Raw.drop(columns=['Name', 'Sex', target]) # Features for ML (excluding identifier and target)
y = X_Raw[target].values.reshape(-1, 1) 
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

pca_components = 3

pca = PCA(n_components=pca_components)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

variance_retained = np.sum(pca.explained_variance_ratio_)
print(f"Variance Retained after PCA: {variance_retained:.2%}")

X_train_tensor = torch.tensor(X_train_pca, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_pca, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

class FNN(nn.Module):
    def __init__(self, input_dim, dropout_rate=0.3):
        super(FNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        out = self.fc3(out)
        return out
    
model = FNN(input_dim=pca_components)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
epochs = 1000
loss_history = []
val_loss_history = []
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    predictions = model(X_train_tensor)
    loss = criterion(predictions, y_train_tensor)
    loss_history.append(loss.item())
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_predictions = model(X_test_tensor)
        val_loss = criterion(val_predictions, y_test_tensor)
        val_loss_history.append(val_loss.item())
    if (epoch+1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

model.eval()
with torch.no_grad():
    final_predictions = model(X_test_tensor).numpy()
mae = mean_absolute_error(y_test, final_predictions)
print(f"Mean Absolute Error (MAE): {mae:.2f} GL Points)")
X_full_scaled = scaler.transform(X)
X_full_pca = pca.transform(X_full_scaled)
X_full_tensor = torch.tensor(X_full_pca, dtype=torch.float32)
with torch.no_grad():
    all_predictions = model(X_full_tensor).numpy()

nn_results_data = pd.DataFrame({
    'Name': X_Raw['Name'].values,
    'Actual_GL': y.flatten(),
    'Predicted_GL': all_predictions.flatten()
}).sort_values(by='Predicted_GL', ascending=False)

print("\nTop 10 Sheffield Predictions:")
print(nn_results_data.head(10))

nn_results_data.to_csv('./resultdata/nn_predictions.csv', index=False)

plt.plot(loss_history, color='#8e44ad', label='Training Loss', linewidth=2)
plt.plot(val_loss_history, color='#e74c3c', label='Validation Loss', linewidth=2, linestyle='--')
plt.title("Neural Network Optimization (Global PCA Features)", fontsize=14, fontweight='bold')
plt.xlabel("Epochs", fontsize=12)
plt.ylabel("Mean Squared Error (MSE)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()


#Linear Regression Plot

actuals = y_test.flatten()
predictions = final_predictions.flatten()

errors = np.abs(actuals - predictions)

plt.figure(figsize=(10, 8))
sns.set_theme(style="whitegrid")

# The Scatter Plot (Colored by Error)
scatter = plt.scatter(actuals, predictions, c=errors, cmap='coolwarm', alpha=0.8, edgecolors='w', s=80)

cbar = plt.colorbar(scatter)
cbar.set_label('Prediction Error (GL Points)', fontsize=12)

# Prediction Boundary (y = x)
min_val = min(actuals.min(), predictions.min()) - 5
max_val = max(actuals.max(), predictions.max()) + 5
plt.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--', linewidth=2, label='Perfect Prediction (y = x)')

m, b = np.polyfit(actuals, predictions, 1)
reg_x = np.array([min_val, max_val])
reg_y = m * reg_x + b
plt.plot(reg_x, reg_y, color='#e74c3c', linestyle='-', linewidth=3, 
label=f'NN Trendline (y = {m:.2f}x + {b:.2f})')

# Chart Formatting
plt.title('Neural Network: Actual vs. Predicted GL with Regression Trendline', fontsize=15, fontweight='bold')
plt.xlabel('Actual Sheffield GL Points', fontsize=14)
plt.ylabel('Predicted Sheffield GL Points', fontsize=14)
plt.legend(fontsize=12, loc='upper left')
mae_nn = np.mean(errors)
plt.text(max_val - 35, min_val + 5, f'MAE: {mae_nn:.2f} GL Points', 
fontsize=12, bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray'))
plt.tight_layout()
plt.savefig('./plots/nn_regression_analysis.png', dpi=300)
plt.show()