# California House Price Prediction

A machine learning project that predicts median house prices in California using **Linear Regression**. The model is trained on the [California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) from scikit-learn and deployed as a web application with Flask.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Pipeline](#model-pipeline)
- [Evaluation Metrics](#evaluation-metrics)
- [Software and Tools](#software-and-tools)

## Overview

This project demonstrates an end-to-end machine learning workflow:

1. **Data loading** from scikit-learn's built-in California Housing dataset
2. **Exploratory Data Analysis (EDA)** with correlation analysis and visualizations
3. **Data preprocessing** including train/test split and feature standardization
4. **Model training** using Linear Regression
5. **Model evaluation** with MAE, MSE, R², and Adjusted R²
6. **Deployment** via Flask using a pickled model file

## Dataset

The California Housing dataset contains **20,640 samples** with **8 features**:

| Feature | Description |
|---------|-------------|
| `MedInc` | Median income in block group (in tens of thousands of dollars) |
| `HouseAge` | Median house age in block group |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

**Target variable:** `MedHouseValue` — Median house value (in hundreds of thousands of dollars)

## Project Structure

```
California_Houses_Prices/
├── Cali_House_Price_with_LinearReg.ipynb   # Jupyter notebook with full analysis
├── regmodel.pkl                            # Pickled Linear Regression model
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation
└── .gitignore                              # Git ignore rules
```

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/hoangnehyhy/California_Houses_Prices.git
   cd California_Houses_Prices
   ```

2. **Create a virtual environment**

   ```bash
   conda create -p venv python==3.10 -y
   conda activate ./venv
   ```

   Or using `venv`:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/macOS
   venv\Scripts\activate      # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Notebook

Open and run the Jupyter notebook to explore the full analysis pipeline:

```bash
jupyter notebook Cali_House_Price_with_LinearReg.ipynb
```

### Using the Trained Model

Load the pickled model in Python to make predictions:

```python
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler

model = pickle.load(open("regmodel.pkl", "rb"))
# Prepare your input data (8 features), standardize, then predict
```

## Model Pipeline

1. **Load Data** — Fetch the California Housing dataset via `sklearn.datasets.fetch_california_housing()`
2. **EDA** — Compute correlation matrix, pair plots, and scatter/regression plots (MedInc vs. MedHouseValue)
3. **Train/Test Split** — 70/30 split with `random_state=42`
4. **Standardization** — Apply `StandardScaler` (fit on train, transform both train and test)
5. **Train** — Fit a `LinearRegression` model
6. **Evaluate** — Compute residuals, plot distributions, and calculate error metrics
7. **Pickle** — Save the trained model to `regmodel.pkl` for deployment

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **MAE** (Mean Absolute Error) | Average absolute difference between predicted and actual values |
| **MSE** (Mean Squared Error) | Average squared difference between predicted and actual values |
| **R² Score** | Proportion of variance explained by the model |
| **Adjusted R²** | R² adjusted for the number of predictors |

## Software and Tools

| Tool | Purpose |
|------|---------|
| [Python 3.10+](https://www.python.org/) | Programming language |
| [Jupyter Notebook](https://jupyter.org/) | Interactive analysis |
| [scikit-learn](https://scikit-learn.org/) | ML model and dataset |
| [Flask](https://flask.palletsprojects.com/) | Web deployment |
| [pandas](https://pandas.pydata.org/) | Data manipulation |
| [NumPy](https://numpy.org/) | Numerical computing |
| [Matplotlib](https://matplotlib.org/) | Visualization |
| [Seaborn](https://seaborn.pydata.org/) | Statistical visualization |
| [Git](https://git-scm.com/) | Version control |