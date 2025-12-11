import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the CLEANED dataset
df = pd.read_csv("cleaned_supply_chain_data.csv")

# Normalize column names for safety
df.columns = df.columns.str.strip().str.lower()

# 2. -------- Remove SKU (identifier) --------
if "sku" in df.columns:
    df = df.drop(columns=["sku"])
print("SKU present in df columns after drop:", "sku" in df.columns)

# 3. -------- Feature Engineering --------
# Avoid division by zero with +1
df["revenue_per_unit"] = df["revenue_generated"] / (df["number_of_products_sold"] + 1)
df["cost_per_unit"] = df["manufacturing_costs"] / (df["production_volumes"] + 1)
df["stockout_risk"] = df["stock_levels"] / (df["order_quantities"] + 1)

print("\n===== DATA SAMPLE WITH ENGINEERED FEATURES =====")
print(df.head())

# 4. -------- Encode categorical variables --------
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("\nCategorical columns before encoding:", cat_cols)

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Double-check no SKU-related dummy slipped in
sku_cols = [c for c in df_encoded.columns if "sku" in c.lower()]
print("SKU columns remaining after encoding:", sku_cols)

print("\nShape after encoding:", df_encoded.shape)

# 5. -------- Define features (X) and target (y) --------
target_col = "revenue_generated"

X = df_encoded.drop(columns=[target_col])
y = df_encoded[target_col]

# 6. -------- Train / Test Split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain shape:", X_train.shape, " Test shape:", X_test.shape)

# 7. -------- Train a Regression Model --------
model = LinearRegression()
model.fit(X_train, y_train)

# 8. -------- Evaluate the Model --------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE (Revenue Prediction) =====")
print(f"MAE (Mean Absolute Error): {mae:.2f}")
print(f"R² Score: {r2:.3f}")

# 9. -------- Show top drivers by absolute coefficient --------
coef_series = pd.Series(model.coef_, index=X.columns).sort_values(
    key=abs, ascending=False
)
print("\nTop 10 drivers of revenue (by absolute coefficient):")
print(coef_series.head(10))
