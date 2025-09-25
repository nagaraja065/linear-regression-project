import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def evaluate_regression(y_true, y_pred):
    return {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'MSE': float(mean_squared_error(y_true, y_pred)),
        'R2': float(r2_score(y_true, y_pred))
    }

def save_metrics(metrics: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)

def plot_regression_simple(X, y, model, output_path):
    # X: single-feature numpy array or pandas Series
    plt.figure(figsize=(8,6))
    plt.scatter(X, y, label='data', alpha=0.6)
    # regression line
    xs = np.linspace(X.min(), X.max(), 100)
    ys = model.predict(xs.reshape(-1,1))
    plt.plot(xs, ys, linewidth=2, label='regression line')
    plt.xlabel('Feature')
    plt.ylabel('Target')
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()

def plot_predictions(y_true, y_pred, output_path):
    plt.figure(figsize=(8,6))
    plt.scatter(range(len(y_true)), y_true, label='true', alpha=0.6)
    plt.scatter(range(len(y_pred)), y_pred, label='pred', alpha=0.6)
    plt.legend()
    plt.xlabel('Sample index')
    plt.ylabel('Target')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
