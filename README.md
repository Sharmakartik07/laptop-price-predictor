# 💻 LaptopIQ — Laptop Price Predictor

An AI-powered laptop price estimator with an in-browser dataset upload and retraining feature.

## ✨ Features

- **Instant price prediction** based on Brand, CPU, GPU, RAM, Storage, Screen Size, Resolution, OS, and Build Type
- **Upload your own CSV dataset** and retrain the model live in the browser
- **Auto column mapping** — paste any CSV and it detects your headers automatically
- **Live training log** with progress bar and model metrics (R², MAE)
- **Downloadable CSV template** to get started with your own data
- Zero backend required — runs entirely in the browser

## 🚀 Live Demo

👉 **[Open LaptopIQ](https://YOUR-USERNAME.github.io/laptop-price-predictor/laptop_price_predictor.html)**

## 📁 Files

| File | Description |
|------|-------------|
| `laptop_price_predictor.html` | Full web app — open in any browser |
| `laptop_price_predictor.py` | Python ML model (scikit-learn, Gradient Boosting) |
| `laptop_model.pkl` | Pre-trained model + encoders |

## 🧠 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Gradient Boosting Regressor (built-in) / Linear Regression (custom dataset) |
| Training samples | 3,000 synthetic laptops |
| R² Score | 0.950 |
| Mean Absolute Error | ~$195 |
| Features | Brand, CPU, GPU, RAM, Storage, Screen Size, Resolution, OS, Build Type |

## 📊 Upload Your Own Dataset

Your CSV needs these columns (download the template from inside the app):
```
Brand, RAM_GB, Storage_GB, CPU, GPU, Screen_Size, Resolution, OS, Build_Type, Price_USD
```

The app will auto-detect your column names, let you remap them, preview your data, and train a new model in seconds.

## 🛠 Run the Python Model Locally
```bash
pip install scikit-learn pandas numpy
python laptop_price_predictor.py
```

## 📄 License

MIT
