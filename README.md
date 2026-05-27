# Pakistan Food Price Intelligence

Pakistan ke 5 major food commodities (Ghee, Cooking Oil, Lentils, Rice, Wheat) ki prices predict karne ka end-to-end ML system. Real economic indicators use karta hai — USD/PKR rate, Brent crude oil, inflation, GDP growth, aur weather data — aur FastAPI ke zariye live predictions deta hai.

**MLOps industry-standard pipeline follow ki gayi hai** jisme har component alag module hai, artifacts automatically save hote hain, aur har training run ka complete record rehta hai.

---

## MLOps Pipeline

Hum ne production-grade MLOps pipeline banai hai jisme 4 modular components hain. Har component apna kaam karta hai aur next ko artifact pass karta hai.

```
Data Ingestion → Data Validation → Data Transformation → Model Trainer
```

### 1. Data Ingestion
Raw CSV se data load karta hai, train/test split karta hai, aur dono files `artifacts/` mein timestamp folder ke saath save karta hai. Har run ka data alag folder mein hota hai taake reproducibility mile.

### 2. Data Validation
Schema check karta hai — saare expected columns hain ya nahi, correct data types hain ya nahi. Statistical drift report bhi generate karta hai (`report.yaml`) jo batata hai ke naye data ka distribution training data se kitna alag hai.

### 3. Data Transformation
KNN Imputer se missing values fill karta hai, RobustScaler se features normalize karta hai (outliers ke against robust hai). Processed arrays `.npy` format mein save hote hain aur preprocessor object `preprocessing.pkl` mein.

### 4. Model Trainer
Har commodity ke liye alag model train hota hai. 5 candidate models (XGBoost, LightGBM, RandomForest, GradientBoosting, Ridge) ko 3-fold cross-validation se compare karta hai aur best model select karke `final_model/` mein save karta hai.

---

## Model Performance

5 models CV se compare hote hain, best automatically select hota hai:

| Metric | Train | Test |
|---|---|---|
| R² | 0.9937 | 0.9739 |
| MAE | 3.20 PKR | 4.70 PKR |
| RMSE | 4.80 PKR | 8.33 PKR |

Train/Test gap ~2% hai jo acceptable hai. Pehle 99.9% R² tha jo data leakage ki wajah se tha — `food_basket_price`, `affordability_index`, aur `year` columns drop karke fix kiya.

---

## Live Prediction

App real-time data fetch karta hai aur prediction form auto-fill karta hai:

- **USD/PKR** — ExchangeRate API
- **Brent Oil** — Yahoo Finance
- **Weather** — Open-Meteo (free, no key)
- **Inflation / GDP** — World Bank API

Predict button dabane ke baad 5 commodities ki prices, food basket total, aur affordability index milta hai.