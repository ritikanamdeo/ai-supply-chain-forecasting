
import os

# Create folder for plots
if not os.path.exists("plots"):
    os.makedirs("plots")


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("cleaned_supply_chain_data.csv")

print("\n===== BASIC INFO =====")
print(df.info())

# --- 1. Price Distribution ---
plt.figure(figsize=(8,5))
sns.histplot(df['price'], kde=True, color='blue')
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("plots/price_distribution.png", dpi=300, bbox_inches='tight')
 # save the plot
plt.show()

# --- 2. Demand Distribution (Number of products sold) ---
plt.figure(figsize=(8,5))
sns.histplot(df['number_of_products_sold'], kde=True, color='green')
plt.title("Demand Distribution")
plt.xlabel("Units Sold")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("plots/demand_distribution.png", dpi=300, bbox_inches='tight') # save the plot
plt.show()

# --- 3. Defect Rate Distribution ---
plt.figure(figsize=(8,5))
sns.histplot(df['defect_rates'], kde=True, color='red')
plt.title("Defect Rate Distribution")
plt.xlabel("Defect Rate")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("plots/defect_rate_distribution.png", dpi=300, bbox_inches='tight')  # save the plot
plt.show()

# --- 4. Relationship: Price vs Revenue ---
plt.figure(figsize=(6,5))
sns.scatterplot(x=df['price'], y=df['revenue_generated'])
plt.title("Price vs Revenue")
plt.tight_layout()
plt.savefig("plots/price_vs_revenue_relation.png", dpi=300, bbox_inches='tight') # save the plot
plt.show()

# --- 5. Correlation Heatmap ---
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png", dpi=300, bbox_inches='tight') # save the plot
plt.show()
