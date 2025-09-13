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

# Model with the 2 best X's

# Calculate the absolute correlation of each feature with the target 'y'
correlations = df.corr(numeric_only=True)['y'].abs().sort_values(ascending=False)

# Get the names of the top two features (excluding 'y')
best_two_x_features = correlations.index[1:3].tolist()
print(f"The two best predictors are: {best_two_x_features}")

# Prepare the data with the two best features
X2 = df[best_two_x_features]

# Create and train the two-variable linear regression model
model_2x = LinearRegression()
model_2x.fit(X2, y)

# Evaluate the new model
y_pred_2x = model_2x.predict(X2)
r2_2x = r2_score(y, y_pred_2x)

# Print the results for the second model
print(f"Model Formula: y = {model_2x.coef_[0]:.2f} * {best_two_x_features[0]} + {model_2x.coef_[1]:.2f} * {best_two_x_features[1]} + {model_2x.intercept_:.2f}")
print(f"R-squared: {r2_2x:.3f}")