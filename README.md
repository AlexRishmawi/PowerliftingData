# 🏋️‍♂️ Powerlifting GL Point Predictor & Podium Forecaster

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)

## 📌 Project Overview
In powerlifting, determining the absolute "best" lifter across varying body weights and divisions is a complex non-linear problem. The introduction of the Goodlift (GL) points system attempted to normalize this by evaluating relative strength, but predicting human athletic trajectories remains notoriously difficult due to feature collinearity.

This project executes a multi-stage machine learning study to forecast a powerlifter's GL score and predict weight-class champions. It compares constrained optimization algorithms against unconstrained deep learning architectures to map physiological ceilings.

## 📊 Dataset
Data is sourced and cleaned from the **OpenIPF-latest** powerlifting competition records:
https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html
* **Target Variable:** `Max_GL` (Equivalent to 'Goodlift' from original dataset. The lifter's projected Goodlift points at the championship level).
* **Demographics:** `Sex`, `Age`, `BodyweightKg`, `BodyweightKg_Std`
* **Time-Series Performance:** `MeetCount`, and GL scores from the 3 most recent meets.

## 🔬 Methodology & Architecture

### 1. Baseline Optimization (Linear Regression)
To establish a predictive baseline, a standard **Linear Regression** model was applied directly to the raw feature space. Utilizing Ordinary Least Squares (OLS), this unconstrained algorithm attempts to draw a multidimensional line of best fit across both biological metrics and historical performance. While computationally efficient, this baseline explicitly highlights the dataset's inherent challenges: feeding highly correlated historical scores directly into a linear model introduces multicollinearity, limiting its ability to accurately predict non-linear, elite strength trajectories.

$$ \widehat{\text{Max GL}} = \beta_0 + \beta_1(\text{Sex}) + \beta_2(\text{Age}) + \beta_3(\text{BW}) + \beta_4(\text{BW Std}) + \beta_5(\text{Meets}) + \beta_6(\text{GL}_{t-1}) + \beta_7(\text{GL}_{t-2}) + \beta_8(\text{GL}_{t-3}) + \beta_9(\text{Days}) $$

### 2. Constrained Optimization (Support Vector Regression)
To handle severe outliers (e.g., catastrophic bomb-outs or unprecedented world records), a baseline SVR was implemented using a Radial Basis Function (RBF) kernel. The algorithm minimizes the objective function while ignoring errors within an $\epsilon$-insensitive tube:

$$\min_{\mathbf{w}, b, \xi, \xi^{\ast}} \frac{1}{2} ||\mathbf{w}||^2 + C \sum_{i=1}^{n} (\xi_i + \xi_i^{\ast})$$

### 3. Unconstrained Deep Learning (PyTorch FNN)
To capture the highly non-linear relationship between biological limits and strength trajectories, an unconstrained Feed-Forward Neural Network was architected using **PyTorch**.
* **Architecture:** 3 Fully Connected Layers + ReLU Activations.
* **Regularization:** Dropout ($p=0.2$) and Weight Decay (L2).
* **Loss:** Mean Squared Error (MSE) optimized via Adam.

### 4. Pointwise Ranking
To forecast individual weight class champions, regression outputs were converted using a pointwise ranking methodology. Lifters were grouped by `Sex` and `WeightClassKg`, and continuous GL predictions were sorted sequentially to extract podium placements.

## 🛠️ Tech Stack
* **Data Wrangling:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (PCA, SVR, Pipelines, Scaling)
* **Deep Learning:** `PyTorch` (Neural Network, Tensors, Autograd)
* **Data Visualization:** `matplotlib`, `seaborn`

## 🚀 Setup and Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AlexRishmawi/PowerliftingData.git
   cd PowerliftingData
   pip install -r requirements.txt

2. Download Dataset:
   https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html
   
