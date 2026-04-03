"""
Laptop Price Predictor
======================
Trains a Random Forest model on synthetic laptop data and exports it.
Features: Brand, RAM, Storage, CPU, GPU, Screen Size, Resolution, OS, Build Type
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. Synthetic Dataset Generation
# ─────────────────────────────────────────────
np.random.seed(42)
N = 3000

brands = ["Apple", "Dell", "HP", "Lenovo", "Asus", "Acer", "MSI", "Razer", "Samsung", "Microsoft"]
brand_multiplier = {
    "Apple": 1.45, "Dell": 1.05, "HP": 0.95, "Lenovo": 1.00,
    "Asus": 0.98, "Acer": 0.88, "MSI": 1.20, "Razer": 1.35,
    "Samsung": 1.10, "Microsoft": 1.15
}

cpus = ["Intel i3", "Intel i5", "Intel i7", "Intel i9", "AMD Ryzen 3", "AMD Ryzen 5", "AMD Ryzen 7", "AMD Ryzen 9", "Apple M1", "Apple M2", "Apple M3"]
cpu_base = {
    "Intel i3": 200, "Intel i5": 350, "Intel i7": 500, "Intel i9": 700,
    "AMD Ryzen 3": 180, "AMD Ryzen 5": 320, "AMD Ryzen 7": 480, "AMD Ryzen 9": 650,
    "Apple M1": 600, "Apple M2": 750, "Apple M3": 900
}

gpus = ["Integrated", "NVIDIA GTX 1650", "NVIDIA RTX 3050", "NVIDIA RTX 3060", "NVIDIA RTX 3070", "NVIDIA RTX 4060", "NVIDIA RTX 4070", "AMD Radeon RX 6600", "Apple GPU 7-core", "Apple GPU 10-core"]
gpu_base = {
    "Integrated": 0, "NVIDIA GTX 1650": 150, "NVIDIA RTX 3050": 250,
    "NVIDIA RTX 3060": 350, "NVIDIA RTX 3070": 500, "NVIDIA RTX 4060": 450,
    "NVIDIA RTX 4070": 650, "AMD Radeon RX 6600": 300, "Apple GPU 7-core": 200, "Apple GPU 10-core": 350
}

oss = ["Windows 11", "macOS", "Linux", "ChromeOS"]
os_mult = {"Windows 11": 1.0, "macOS": 1.2, "Linux": 0.9, "ChromeOS": 0.8}

build_types = ["Consumer", "Business", "Gaming", "Ultrabook", "Workstation", "Chromebook"]
build_mult = {"Consumer": 1.0, "Business": 1.1, "Gaming": 1.3, "Ultrabook": 1.2, "Workstation": 1.5, "Chromebook": 0.75}

ram_options = [4, 8, 16, 32, 64]
storage_options = [128, 256, 512, 1024, 2048]
screen_sizes = [11.6, 13.3, 14.0, 15.6, 16.0, 17.3]
resolutions = ["HD (1366x768)", "FHD (1920x1080)", "QHD (2560x1440)", "4K (3840x2160)"]
res_mult = {"HD (1366x768)": 0.90, "FHD (1920x1080)": 1.0, "QHD (2560x1440)": 1.15, "4K (3840x2160)": 1.30}

rows = []
for _ in range(N):
    brand = np.random.choice(brands)
    cpu = np.random.choice(cpus)
    gpu = np.random.choice(gpus)
    ram = np.random.choice(ram_options)
    storage = np.random.choice(storage_options)
    screen = np.random.choice(screen_sizes)
    res = np.random.choice(resolutions)
    os = np.random.choice(oss)
    build = np.random.choice(build_types)

    # Force Apple products to macOS
    if brand == "Apple":
        os = "macOS"
        if "Apple" not in cpu:
            cpu = np.random.choice(["Apple M1", "Apple M2", "Apple M3"])
        if "Apple" not in gpu:
            gpu = np.random.choice(["Apple GPU 7-core", "Apple GPU 10-core"])

    # Force ChromeOS to Chromebook
    if os == "ChromeOS":
        build = "Chromebook"

    base = 400
    price = (
        base
        + cpu_base[cpu]
        + gpu_base[gpu]
        + (ram / 8) * 80
        + (storage / 256) * 60
        + (screen - 13) * 15
    )
    price *= brand_multiplier[brand] * os_mult[os] * build_mult[build] * res_mult[res]
    price += np.random.normal(0, price * 0.06)  # 6% noise
    price = max(200, round(price, 2))

    rows.append({
        "Brand": brand, "CPU": cpu, "GPU": gpu, "RAM_GB": ram,
        "Storage_GB": storage, "Screen_Size": screen, "Resolution": res,
        "OS": os, "Build_Type": build, "Price_USD": price
    })

df = pd.DataFrame(rows)
print(f"Dataset: {len(df)} samples")
print(f"Price range: ${df.Price_USD.min():.0f} – ${df.Price_USD.max():.0f}")
print(f"Mean price: ${df.Price_USD.mean():.0f}\n")

# ─────────────────────────────────────────────
# 2. Encoding
# ─────────────────────────────────────────────
categorical_cols = ["Brand", "CPU", "GPU", "Resolution", "OS", "Build_Type"]
encoders = {}

df_enc = df.copy()
for col in categorical_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df[col])
    encoders[col] = le

feature_cols = ["Brand", "RAM_GB", "Storage_GB", "CPU", "GPU", "Screen_Size", "Resolution", "OS", "Build_Type"]
X = df_enc[feature_cols]
y = df_enc["Price_USD"]

# ─────────────────────────────────────────────
# 3. Train / Test Split & Model
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Test MAE:  ${mae:.2f}")
print(f"Test R²:   {r2:.4f}\n")

cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print(f"5-Fold CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")

# Feature importance
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("Feature Importances:")
for feat, imp in importances.items():
    print(f"  {feat:<15} {imp:.3f}")

# ─────────────────────────────────────────────
# 4. Save Model + Encoders
# ─────────────────────────────────────────────
artifact = {
    "model": model,
    "encoders": encoders,
    "feature_cols": feature_cols,
    "options": {
        "brands": sorted(brands),
        "cpus": sorted(cpus),
        "gpus": sorted(gpus),
        "ram_options": ram_options,
        "storage_options": storage_options,
        "screen_sizes": screen_sizes,
        "resolutions": resolutions,
        "os_options": sorted(oss),
        "build_types": sorted(build_types),
    },
    "metrics": {"mae": mae, "r2": r2}
}

with open("/home/claude/laptop_model.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("\n✅ Model saved to laptop_model.pkl")

# ─────────────────────────────────────────────
# 5. Quick Sanity Check
# ─────────────────────────────────────────────
def predict_price(brand, ram, storage, cpu, gpu, screen, resolution, os, build):
    row = {}
    for col in categorical_cols:
        val = locals()[col.lower()] if col.lower() in locals() else locals().get(col)
    
    vals = {
        "Brand": brand, "CPU": cpu, "GPU": gpu, "RAM_GB": ram,
        "Storage_GB": storage, "Screen_Size": screen, "Resolution": resolution,
        "OS": os, "Build_Type": build
    }
    enc_row = {}
    for col in feature_cols:
        v = vals[col]
        if col in encoders:
            enc_row[col] = encoders[col].transform([v])[0]
        else:
            enc_row[col] = v
    
    X_new = pd.DataFrame([enc_row])[feature_cols]
    return model.predict(X_new)[0]

tests = [
    ("Apple", 16, 512, "Apple M2", "Apple GPU 10-core", 13.3, "FHD (1920x1080)", "macOS", "Ultrabook"),
    ("Acer", 8, 256, "Intel i5", "Integrated", 15.6, "FHD (1920x1080)", "Windows 11", "Consumer"),
    ("MSI", 32, 1024, "Intel i9", "NVIDIA RTX 4070", 17.3, "QHD (2560x1440)", "Windows 11", "Gaming"),
]
print("\nSanity checks:")
for t in tests:
    p = predict_price(*t)
    print(f"  {t[0]} {t[2]}GB RAM {t[8]}: ${p:.0f}")
