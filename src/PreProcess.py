import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('retail_price_optimization.csv')

# 1. Encode product_id + category
df['product_combo'] = df['product_id'].astype(str) + '_' + df['product_category_name'].astype(str)
df['enc_prod_id'] = pd.Categorical(df['product_combo']).codes
df = df.drop(['product_combo', 'product_id', 'product_category_name'], axis=1)

# 2. Convert date to YYMM integer
df['month_year'] = pd.to_datetime(df['month_year'], format='%d-%m-%Y')
df['month_year'] = (df['month_year'].dt.year % 100) * 100 + df['month_year'].dt.month

# 3. Check result
print("Encoded product IDs:", df['enc_prod_id'].nunique())
print("Month-year range:", df['month_year'].min(), "to", df['month_year'].max())
print("\nFirst 5 rows:")
print(df[['enc_prod_id', 'month_year']].head())

# 4. Save preprocessed data
df.to_csv('preprocessed_data.csv', index=False)