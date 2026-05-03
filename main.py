import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Load datasets
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Remove outliers - following the author's advice on large houses with low prices
train = train.drop(train[(train['GrLivArea'] > 4000) & (train['SalePrice'] < 300000)].index)

# Feature engineering helper
def prepare_data(df):
    # Calculate total square footage
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    # Interaction term: Quality * Living Area
    df['Qual_SF'] = df['OverallQual'] * df['GrLivArea']
    # Aggregating all bathroom types
    df['TotalBath'] = df['FullBath'] + (0.5 * df['HalfBath']) + df['BsmtFullBath'] + (0.5 * df['BsmtHalfBath'])
    return df

train = prepare_data(train)
test = prepare_data(test)

# Feature selection
numeric_features = [
    'LotArea', 'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 
    'TotalSF', 'TotalBath', 'Qual_SF', 'Fireplaces', 'GarageCars', 'GarageArea'
]
categorical_features = ['Neighborhood', 'ExterQual', 'KitchenQual', 'Foundation']

features = numeric_features + categorical_features
X = train[features]
y = train.SalePrice
X_test = test[features]

# One-hot encoding and aligning columns
X_encoded = pd.get_dummies(X)
X_test_encoded = pd.get_dummies(X_test)
X_encoded, X_test_encoded = X_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0)

# Fill missing values
imputer = SimpleImputer(strategy='median')
X_final = imputer.fit_transform(X_encoded)
X_test_final = imputer.transform(X_test_encoded)

# Model setup: RF with tuned hyperparameters to minimize overfitting
model = RandomForestRegressor(
    n_estimators=1000,
    max_features='sqrt',
    max_depth=20,
    min_samples_leaf=2,
    random_state=1,
    n_jobs=-1
)

# Local validation check
X_train_sub, X_val_sub, y_train_sub, y_val_sub = train_test_split(X_final, y, test_size=0.2, random_state=1)
model.fit(X_train_sub, y_train_sub)
val_preds = model.predict(X_val_sub)
print(f"Validation MAE: {mean_absolute_error(y_val_sub, val_preds):.2f}")

# Train on full dataset and export results
model.fit(X_final, y)
final_preds = model.predict(X_test_final)

output = pd.DataFrame({'Id': test.Id, 'SalePrice': final_preds})
output.to_csv('submission.csv', index=False)
print("Submission file ready!")