import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

data = {
    'Age': [22, 25, np.nan, 35, 40, 28, 50, 45, 30, np.nan],
    'Salary': [2500, 3000, 4000, np.nan, 6000,
               3500, 8000, 7500, 4200, 5000],
    'Experience': [1, 2, 3, 8, 12, 4, 20, 15, 5, 7],
    'Purchased': [0, 0, 0, 1, 1, 0, 1, 1, 0, 1]
}
df = pd.DataFrame(data)

# 1) Missing values
print(df.isna().sum())

# 2) Median imputation
medians = df[['Age', 'Salary']].median()
df[['Age', 'Salary']] = df[['Age', 'Salary']].fillna(medians)

# 3) IQR outliers
for col in ['Age', 'Salary', 'Experience']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(col, "Outliers:", outliers.index.tolist())

# 4) MinMaxScaler
scaler = MinMaxScaler()
df[['Age_scaled', 'Salary_scaled']] = scaler.fit_transform(df[['Age', 'Salary']])

# 5) New feature
df['Salary_Per_Experience'] = df['Salary'] / df['Experience']

# 6) X and y
X = df[['Age_scaled', 'Salary_scaled', 'Experience', 'Salary_Per_Experience']]
y = df['Purchased']
