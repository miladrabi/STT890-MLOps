import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset from the CSV file
# The first column is index column
try:
    df = pd.read_csv('sampregdata.csv', index_col=0)
except FileNotFoundError:
    print("Error: 'sampregdata (1).csv' not found. Make sure the file is in the same directory as the script.")
    exit()

# Define the target variable
y = df['y']

# Model with the 1 best X

# Calculate the absolute correlation of each feature with the target 'y'
correlations = df.corr(numeric_only=True)['y'].abs().sort_values(ascending=False)

# Get the name of the feature with the highest correlation (the second item in the list, after 'y' itself)
best_single_x_feature = correlations.index[1]
print(f"The best single predictor is: '{best_single_x_feature}'")

# Prepare the data for scikit-learn
X1 = df[[best_single_x_feature]]

# Create and train the single-variable linear regression model
model_1x = LinearRegression()
model_1x.fit(X1, y)

# Evaluate the model
y_pred_1x = model_1x.predict(X1)
r2_1x = r2_score(y, y_pred_1x)

# Print the results for the first model
print(f"Model Formula: y = {model_1x.coef_[0]:.2f} * {best_single_x_feature} + {model_1x.intercept_:.2f}")
print(f"R-squared: {r2_1x:.3f}")