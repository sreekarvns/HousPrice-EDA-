# 🏠 House Price Prediction - EDA & ML Pipeline

A complete machine learning project for predicting Indian housing prices using exploratory data analysis and multiple regression models.

## 📋 Project Overview

**Objective:** Analyze the Indian housing market and build a predictive system for estimating house prices.

| Item | Details |
|------|---------|
| **Dataset** | Indian Housing Prices (Kaggle) |
| **Records** | 250,000+ property listings |
| **Best Model** | Random Forest (99.49% R² Score) |
| **Lowest Error** | ₹7.87 Lakhs MAE |

---

## 📊 Dataset Features

| Type | Features |
|------|----------|
| **Numerical** | Size (sq.ft), BHK, Age, Floor, Price per sq.ft |
| **Categorical** | City, State, Property Type, Furnished Status |
| **Target** | Price in Lakhs (₹) |

---

## 🔄 ML Pipeline Steps

| Step | Description |
|------|-------------|
| 1 | Data Collection & Loading |
| 2 | EDA - Distributions, Correlations, Cleaning |
| 3 | Feature Engineering - Missing values, Encoding, Scaling |
| 4 | Train-Test Split (80/20) |
| 5 | Model Selection - Linear, Random Forest, Gradient Boosting |
| 6 | Training & Evaluation - MAE, RMSE, R² |
| 7 | Save Best Model & Forecast |

---

## 🧹 Data Cleaning Techniques

- **Missing Values:** Median (numerical), Mode (categorical)
- **Duplicates:** Removed
- **Outliers:** IQR capping (1.5 × IQR rule)

---

## 🔧 Feature Engineering

- **Encoding:** One-Hot Encoding for City, State, Property Type
- **Scaling:** StandardScaler (Z-score normalization)
- **Features Used:** 68 total columns after encoding

---

## 📈 Visualizations Included

1. **Price Distribution** - Histogram with mean line
2. **Price by Property Type** - Horizontal bar chart
3. **Price vs Size** - Scatter plot with correlation
4. **Top 10 Cities** - Average price comparison
5. **Correlation Heatmap** - Feature relationships
6. **R² Score Comparison** - Model accuracy chart
7. **MAE Comparison** - Prediction error chart

---

## 🤖 Models Compared

| Model | R² Score | MAE (₹ Lakhs) | Status |
|-------|----------|---------------|--------|
| **Random Forest** | 99.49% | ₹7.87L | 🏆 Best |
| **Gradient Boosting** | 99.42% | ₹8.63L | ✅ Excellent |
| **Linear Regression** | 49.01% | ₹81.14L | ⚠️ Poor |

---

## 📐 Evaluation Metrics

| Metric | Description | Interpretation |
|--------|-------------|----------------|
| **R² Score** | Variance explained | 0-1 (higher = better) |
| **MAE** | Mean Absolute Error | ₹ Lakhs (lower = better) |
| **RMSE** | Root Mean Squared Error | Penalizes large errors |

---

## 🚀 How to Run

1. Open the notebook in VS Code or Jupyter
2. Update the dataset path in Cell 2:
   ```python
   df = pd.read_csv(r"path/to/india_housing_prices.csv")
   ```
3. Run all cells sequentially
4. Model will be saved to `models/house_price_model.pkl`

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

---

## 📁 Project Structure

```
EDAhouseprice/
├── models/                    # Saved ML models
├── notebooks/
│   └── 02_EDA_Analysis.ipynb  # Main notebook
└── README.md
```

---

## 📈 5-Year Price Forecast

Based on 8% annual growth rate:

| Year | Predicted Avg Price |
|------|---------------------|
| 2024 | ~₹114L |
| 2025 | ~₹123L |
| 2026 | ~₹133L |
| 2027 | ~₹144L |
| 2028 | ~₹155L |

---

## 💡 Key Insights

✅ **Random Forest** outperforms all models with 99.49% accuracy  
✅ **Tree-based models** handle non-linear housing price relationships better  
✅ **Linear Regression** struggles due to categorical encoding and non-linearity  
✅ **One-Hot Encoding** is essential for proper categorical feature handling  

---

## 👨‍💻 Author

EDA House Price Prediction Project - Internship 2026
