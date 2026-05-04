import numpy as np
import pandas as pd

def pca(X, n_components):
    # Center the data
    X_centered = X - np.mean(X, axis=0)
    
    # Compute the covariance matrix
    covariance_matrix = np.cov(X_centered, rowvar=False)
    print("Covariance Matrix:", covariance_matrix)
    
    # Eigen decomposition of the covariance matrix
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    
    # Sort the eigenvalues and eigenvectors in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # Select the top n_components eigenvectors
    components = sorted_eigenvectors[:, :n_components]
    print("Principal Components (Eigenvectors):", components)
    
    # Project the data onto the selected components
    X_reduced = np.dot(X_centered, components)
    
    return X_reduced, sorted_eigenvalues[:n_components], components

pca_data = pd.read_csv('cleanedData/pre_pca_data.csv')
features = ['Prev_Meet_1_Goodlift', 'Prev_Meet_2_Goodlift', 'Prev_Meet_3_Goodlift']
X = pca_data[features].values
X_reduced, eigenvalues, components = pca(X, n_components=2)
pca_data['Principal Baseline 1'] = X_reduced[:, 0]
pca_data['Principal Momentum 2'] = X_reduced[:, 1]
pca_data.drop(columns=features, inplace=True)
pca_data = pca_data[['Name', 'Age', 'BodyweightKg', 'BodyweightKg_Std', 'MeetCount', 'Max_GL', 'Principal Baseline 1', 'Principal Momentum 2']]
pca_data.to_csv('cleanedData/pca_data.csv', index=False)

