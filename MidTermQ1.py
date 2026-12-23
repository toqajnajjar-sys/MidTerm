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


# 7) Why preprocessing is important

"""
Preprocessing is essential before training any machine learning model:

1. Handling missing values:
   - Most algorithms (KNN, SVM, linear models, etc.) cannot handle NaN
     values and will raise errors or produce unreliable results.
   - Imputing with the median is robust to outliers, unlike the mean.

2. Outlier detection (IQR):
   - Extreme values can distort model parameters, especially for
     distance-based algorithms (KNN, SVM) and linear models.
   - Detecting them early allows us to decide whether to remove, cap,
     or keep them depending on the domain.

3. Feature scaling (MinMaxScaler / StandardScaler):
   - Algorithms based on distances (KNN, SVM) or gradient descent are
     very sensitive to feature scales. Without scaling, a feature like
     Salary (thousands) would dominate Age (tens), biasing the model.
   - Scaling brings all features to a comparable range, improving
     convergence and accuracy.

4. Feature engineering:
   - Creating meaningful features like Salary_Per_Experience can expose
     hidden relationships and improve model performance.
   - It also helps reduce dimensionality and noise.

5. Preventing data leakage:
   - Scaling and imputation must be fitted on the training set only,
     then applied to the test set. Fitting on the full dataset leaks
     information from the test set and produces overly optimistic scores.

In short, preprocessing ensures the data is clean, consistent, and
properly formatted, which directly affects model accuracy, stability,
and generalization to unseen data.
"""
