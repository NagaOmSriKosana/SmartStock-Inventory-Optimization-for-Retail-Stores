import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned data
df = pd.read_csv("cleaned_retail_sales.csv")

# Ensure 'date' is datetime
df['date'] = pd.to_datetime(df['date'])

# ---------- 1. Daily Units Sold Trend ----------
daily_units = df.groupby('date')['units_sold'].sum()
plt.figure(figsize=(10,5))
daily_units.plot()
plt.title('Daily Units Sold Trend')
plt.xlabel('Date')
plt.ylabel('Units Sold')
plt.grid()
plt.show()

# ---------- 2. Monthly Units Sold Trend ----------
monthly_units = df.groupby(df['date'].dt.to_period('M'))['units_sold'].sum()
monthly_units.index = monthly_units.index.to_timestamp()
plt.figure(figsize=(10,5))
monthly_units.plot(kind='bar')
plt.title('Monthly Units Sold Trend')
plt.xlabel('Month')
plt.ylabel('Units Sold')
plt.xticks(rotation=45)
plt.show()

# ---------- 3. Category-wise Units Sold ----------
cat_units = df.groupby('category')['units_sold'].sum().sort_values()
plt.figure(figsize=(8,5))
cat_units.plot(kind='barh')
plt.title('Units Sold by Category')
plt.xlabel('Units Sold')
plt.show()

# ---------- 4. Price Distribution ----------
plt.figure(figsize=(8,5))
plt.hist(df['price'], bins=30, color='skyblue', edgecolor='black')
plt.title('Price Distribution')
plt.xlabel('Price')
plt.ylabel('Count')
plt.show()

# ---------- 5. Discount Distribution ----------
plt.figure(figsize=(8,5))
plt.hist(df['discount(%)'], bins=20, color='salmon', edgecolor='black')
plt.title('Discount Distribution')
plt.xlabel('Discount (%)')
plt.ylabel('Count')
plt.show()

# ---------- 6. Weather-wise Average Units Sold ----------
weather_avg = df.groupby('weather')['units_sold'].mean()
plt.figure(figsize=(8,5))
weather_avg.plot(kind='bar', color='orange')
plt.title('Average Units Sold by Weather')
plt.ylabel('Average Units Sold')
plt.show()

# ---------- 7. Season-wise Total Revenue ----------
df['revenue'] = df['units_sold'] * df['price']
season_rev = df.groupby('season')['revenue'].sum()
plt.figure(figsize=(8,5))
season_rev.plot(kind='bar', color='green')
plt.title('Total Revenue by Season')
plt.ylabel('Revenue')
plt.show()

# ---------- 8. Promotion vs Units Sold ----------
promo = df.groupby('promotion')['units_sold'].sum()
plt.figure(figsize=(6,5))
promo.plot(kind='bar', color='purple')
plt.title('Units Sold: Promotion vs No Promotion')
plt.ylabel('Units Sold')
plt.show()

# ---------- 9. Holiday vs Units Sold ----------
holiday = df.groupby('holiday')['units_sold'].sum()
plt.figure(figsize=(6,5))
holiday.plot(kind='bar', color='teal')
plt.title('Units Sold: Holiday vs Non-Holiday')
plt.ylabel('Units Sold')
plt.show()

# ---------- 10. Demand Level Distribution ----------
plt.figure(figsize=(6,5))
df['demand'].value_counts().plot(kind='pie', autopct='%1.1f%%', startangle=90)
plt.title('Demand Level Distribution')
plt.ylabel('')
plt.show()
