# Linear Regression Project (Task 3)

This repository contains an end-to-end example for **simple & multiple linear regression** using scikit-learn,
based on the internship task PDF you uploaded.

## What is included
- `main.py` — runnable script that:
  1. Loads dataset from `data/housing.csv` (if present).  
  2. If dataset is missing, generates a synthetic demo dataset.  
  3. Performs preprocessing, train-test split, fits `LinearRegression`, evaluates using MAE/MSE/R2, saves model and plot.
- `utils.py` — helper functions for preprocessing, metrics, plotting.
- `requirements.txt` — Python dependencies.
- `README.md` — this file.
- `.gitignore` — common ignores.
- `sample_config.yaml` — example configuration for hyperparameters/paths.
- `data/` — folder where you should place the dataset (`housing.csv`).
- `outputs/` — created at runtime; contains model, plot, and metrics.

## How to use
1. Place your dataset CSV in `data/housing.csv`. If you use the Kaggle dataset, rename the CSV to `housing.csv`.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows use `venv\Scripts\activate`
   pip install -r requirements.txt
   ```
3. Run:
   ```bash
   python main.py
   ```
4. Check `outputs/` for:
   - `model.pkl` — saved trained model
   - `metrics.json` — MAE/MSE/R2
   - `regression_plot.png` — scatter + regression line (for simple regression) or predictions plot (for multiple)

## Notes
- The script will automatically switch to a generated synthetic dataset if `data/housing.csv` is not found. This makes the repository runnable immediately.
- Customize `sample_config.yaml` for changes to test_size, random_state, or target column name.

Good luck and happy modeling! 🚀
