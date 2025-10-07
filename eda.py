import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Correct style for latest matplotlib
plt.style.use("seaborn-v0_8")
sns.set_palette("pastel")


# Step 1: Load Dataset

df = pd.read_csv("retail_sales_dataset.csv")  
print("Dataset shape:", df.shape)
print("\nColumns:", df.columns)
print("\nPreview:\n", df.head())


# Step 2: Data Cleaning

print("\nMissing Values:\n", df.isnull().sum())

# Drop duplicates
df.drop_duplicates(inplace=True)

# Convert Date to datetime
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'])

# Ensure numeric values
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
df['Price per Unit'] = pd.to_numeric(df['Price per Unit'], errors='coerce')
df['Total Amount'] = pd.to_numeric(df['Total Amount'], errors='coerce')

# Remove invalid/negative total amounts
df = df[df['Total Amount'] > 0]

print("\nData after cleaning:", df.shape)

# Step 3: Descriptive Statistics

print("\nDescriptive Statistics (Total Amount):\n", df['Total Amount'].describe())
print("\nMean:", df['Total Amount'].mean())
print("Median:", df['Total Amount'].median())
print("Std Dev:", df['Total Amount'].std())

# Step 4: Time Series Analysis

if 'Date' in df.columns:
    df['Month'] = df['Date'].dt.to_period('M')
    monthly_sales = df.groupby('Month')['Total Amount'].sum()

    plt.figure(figsize=(12,5))
    monthly_sales.plot(marker='o')
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Total Sales")
    plt.grid(True)
    plt.savefig("monthly_sales_trend.png")
    plt.show()


# Step 5: Customer Analysis

if 'Customer ID' in df.columns:
    top_customers = df.groupby('Customer ID')['Total Amount'].sum().sort_values(ascending=False).head(10)

    plt.figure(figsize=(10,5))
    top_customers.plot(kind='bar', color='skyblue')
    plt.title("Top 10 Customers by Sales")
    plt.xlabel("Customer ID")
    plt.ylabel("Total Sales")
    plt.savefig("top_customers.png")
    plt.show()

# Step 6: Product Analysis

if 'Product Category' in df.columns:
    top_products = df.groupby('Product Category')['Total Amount'].sum().sort_values(ascending=False).head(10)

    plt.figure(figsize=(10,5))
    top_products.plot(kind='bar', color='salmon')
    plt.title("Top 10 Product Categories by Sales")
    plt.xlabel("Product Category")
    plt.ylabel("Total Sales")
    plt.savefig("top_products.png")
    plt.show()


# Step 7: Correlation Analysis

plt.figure(figsize=(6,4))
sns.heatmap(df[['Quantity','Price per Unit','Total Amount']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()


# Step 8: Category-wise Analysis

if 'Product Category' in df.columns:
    category_sales = df.groupby('Product Category')['Total Amount'].sum().sort_values(ascending=False)

    plt.figure(figsize=(8,5))
    category_sales.plot(kind='bar', color='lightgreen')
    plt.title("Sales by Product Category")
    plt.xlabel("Category")
    plt.ylabel("Total Sales")
    plt.savefig("category_sales.png")
    plt.show()


# Step 9: Insights & Recommendations

print("\n🔎 Insights & Recommendations:")

# Peak sales month
if 'Date' in df.columns:
    best_month = monthly_sales.idxmax()
    print(f"- Peak sales occurred in {best_month}. Stock and promotions can be increased in this period.")

# Best customer
if 'Customer ID' in df.columns:
    best_customer = top_customers.idxmax()
    print(f"- The most valuable customer is {best_customer}. Consider loyalty rewards for top customers.")

# Best product category
if 'Product Category' in df.columns:
    best_product = top_products.idxmax()
    print(f"- The best-selling product category is {best_product}. Ensure adequate stock and targeted promotions.")

print("- Strong positive correlation found between Quantity and Total Amount. Higher sales mainly come from higher quantities sold.")
print("- Consider personalized promotions, targeted marketing, and inventory planning based on seasonal trends.")
