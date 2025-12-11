import pandas as pd

# Load dataset
df = pd.read_csv("supply_chain_data.csv")

print("\n===== BEFORE CLEANING =====")
print(df.info())

# 1. Standardize column names (snake_case)
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

print("\nUpdated Columns:")
print(df.columns)

# 2. Check for duplicates
duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows: {duplicates}")

# 3. Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# 4. Convert categorical columns to category dtype
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].astype('category')

print("\nCategorical columns converted:")
print(categorical_cols)

# 5. Save cleaned dataset
df.to_csv("cleaned_supply_chain_data.csv", index=False)

print("\n===== CLEANING COMPLETED: cleaned_supply_chain_data.csv CREATED =====")
