import pandas as pd

# Load the dataset
df = pd.read_csv("supply_chain_data.csv")

# Show first few rows
print("\n===== FIRST 5 ROWS =====")
print(df.head())

# Show data types and null counts
print("\n===== INFO =====")
print(df.info())

# Show summary statistics
print("\n===== SUMMARY STATISTICS =====")
print(df.describe(include='all'))
