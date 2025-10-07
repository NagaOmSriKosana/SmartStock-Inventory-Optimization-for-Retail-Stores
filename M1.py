import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def main(): 
    ## Load Data
    df = pd.read_csv("retail_sales_dataset.csv")
    print("Raw Shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head())

    ## Data Cleaning
    # Convert date column
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Drop missing dates
    df = df.dropna(subset=['date'])

    # Fill missing numeric values with 0
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)

    # Remove duplicates
    df = df.drop_duplicates()

    # Sort by product and date
    df = df.sort_values(by=['product_id', 'date'])

    print("\nAfter Cleaning Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    ## Feature Engineering
    # Moving average (7-day rolling window)
    df['units_sold_ma7'] = df.groupby('product_id')['units_sold'].transform(lambda x: x.rolling(7,1).mean())

    # Lag feature (previous day)
    df['lag_1'] = df.groupby('product_id')['units_sold'].shift(1)

    # Revenue
    df['revenue'] = df['units_sold'] * df['price']

    ## Extended EDA (10+ Graphs)

    # 1. Daily total units sold
    daily_sales = df.groupby('date')['units_sold'].sum().reset_index()
    plt.figure(figsize=(10,4))
    plt.plot(daily_sales['date'], daily_sales['units_sold'])
    plt.title("Daily Total Units Sold")
    plt.xlabel("Date")
    plt.ylabel("Units Sold")
    plt.show()

    # 2. Monthly trend
    df['month'] = df['date'].dt.to_period('M')
    monthly_sales = df.groupby('month')['units_sold'].sum().reset_index()
    plt.figure(figsize=(10,4))
    plt.plot(monthly_sales['month'].astype(str), monthly_sales['units_sold'])
    plt.title("Monthly Units Sold")
    plt.xticks(rotation=45)
    plt.show()

    # 3. Category-wise total sales
    cat_sales = df.groupby('category')['units_sold'].sum().sort_values(ascending=False)
    plt.figure(figsize=(8,4))
    sns.barplot(x=cat_sales.index, y=cat_sales.values)
    plt.title("Category-wise Total Units Sold")
    plt.xticks(rotation=45)
    plt.show()

    # 4. Season-wise sales
    season_sales = df.groupby('season')['units_sold'].sum()
    plt.figure(figsize=(6,4))
    season_sales.plot(kind='bar', color='skyblue')
    plt.title("Season-wise Units Sold")
    plt.show()

    # 5. Weather vs sales
    weather_sales = df.groupby('weather')['units_sold'].sum()
    plt.figure(figsize=(6,4))
    weather_sales.plot(kind='bar', color='orange')
    plt.title("Weather-wise Units Sold")
    plt.show()

    # 6. Top 10 best-selling products
    top_products = df.groupby('product_id')['units_sold'].sum().nlargest(10)
    plt.figure(figsize=(10,4))
    top_products.plot(kind='bar', color='green')
    plt.title("Top 10 Best Selling Products")
    plt.show()

    # 7. Discount vs Units Sold
    plt.figure(figsize=(6,4))
    sns.scatterplot(x='discount(%)', y='units_sold', data=df)
    plt.title("Discount vs Units Sold")
    plt.show()

    # 8. Promotion impact on sales
    promo_sales = df.groupby('promotion')['units_sold'].mean()
    plt.figure(figsize=(6,4))
    promo_sales.plot(kind='bar', color='purple')
    plt.title("Average Units Sold - With vs Without Promotion")
    plt.show()

    # 9. Holiday impact on sales
    holiday_sales = df.groupby('holiday')['units_sold'].mean()
    plt.figure(figsize=(6,4))
    holiday_sales.plot(kind='bar', color='red')
    plt.title("Average Units Sold - Holiday vs Non-Holiday")
    plt.show()

    # 10. Price distribution
    plt.figure(figsize=(6,4))
    sns.histplot(df['price'], bins=30, kde=True)
    plt.title("Price Distribution")
    plt.show()

    # 11. Revenue trend
    revenue_daily = df.groupby('date')['revenue'].sum().reset_index()
    plt.figure(figsize=(10,4))
    plt.plot(revenue_daily['date'], revenue_daily['revenue'], color='brown')
    plt.title("Daily Total Revenue")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.show()

    ## Save Preprocessed Data
    df.to_csv("cleaned_retail_sales.csv", index=False)
    print("\nPreprocessed data saved as cleaned_retail_sales.csv")

if __name__ == "__main__":
    main()
