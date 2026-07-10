import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
import joblib

# خواندن داده
data = pd.read_csv("car.csv")

# ورودی‌ها
X = data[["Year", "kms Drivern"]]

# خروجی
y = data["Price"]

# تقسیم داده
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ساخت مدل
model = KNeighborsRegressor(n_neighbors=3)

# آموزش
model.fit(X_train, y_train)

# ذخیره مدل
joblib.dump(model, "model.pkl")

print("Model Saved Successfully")