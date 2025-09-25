import os
import argparse
import yaml
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
from utils import evaluate_regression, save_metrics, plot_regression_simple, plot_predictions

def generate_synthetic(num_samples=300, random_state=42):
    rng = np.random.RandomState(random_state)
    # simple housing-like synthetic dataset
    sqft = rng.normal(1500, 500, size=num_samples).clip(200, 5000)
    bedrooms = rng.randint(1, 6, size=num_samples)
    age = rng.randint(0, 50, size=num_samples)
    # price is roughly linear combination + noise
    price = 50 * sqft + 10000 * bedrooms - 300 * age + rng.normal(0, 20000, size=num_samples)
    df = pd.DataFrame({
        'sqft': sqft,
        'bedrooms': bedrooms,
        'age': age,
        'price': price
    })
    return df

def load_data(path):
    if os.path.exists(path):
        print(f"Loading dataset from {path}")
        df = pd.read_csv(path)
    else:
        print(f"Dataset not found at {path}. Generating synthetic demo dataset.")
        df = generate_synthetic()
    return df

def preprocess(df, target_column):
    # Basic preprocessing: drop NA, select numeric features, separate X/y
    df = df.copy()
    df = df.dropna()
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset columns: {df.columns.tolist()}")
    y = df[target_column].values
    X = df.select_dtypes(include=[float, int]).drop(columns=[target_column], errors='ignore')
    return X, y

def main(config_path='sample_config.yaml'):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    data_path = cfg.get('data_path', 'data/housing.csv')
    target_column = cfg.get('target_column', 'price')
    test_size = cfg.get('test_size', 0.2)
    random_state = cfg.get('random_state', 42)

    df = load_data(data_path)
    X, y = preprocess(df, target_column)

    # If X has one feature -> simple regression else multiple
    is_simple = (X.shape[1] == 1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_regression(y_test, y_pred)

    os.makedirs('outputs', exist_ok=True)
    save_metrics(metrics, 'outputs/metrics.json')
    joblib.dump(model, 'outputs/model.pkl')

    # plotting: if single feature, show regression line, else show predictions vs true
    if is_simple:
        feature_series = X_test.iloc[:,0]
        plot_regression_simple(feature_series.values, y_test, model, 'outputs/regression_plot.png')
    else:
        plot_predictions(y_test, y_pred, 'outputs/predictions_plot.png')

    # print summary
    print('Evaluation metrics:')
    for k,v in metrics.items():
        print(f"  {k}: {v}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='sample_config.yaml', help='Path to config yaml')
    args = parser.parse_args()
    main(args.config)
