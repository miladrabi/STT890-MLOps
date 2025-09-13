# Linear Regression Model Comparison

This project demonstrates the creation and comparison of two linear regression models using Python, pandas, and scikit-learn to predict a target variable `y` from the `sampregdata.csv` dataset.

## Models

This repository contains two models:

1. `model1.py`: A simple linear regression model that uses only the **single best predictor** variable.
2. `model2.py`: A multiple linear regression model that uses the **two best predictor** variables.

## Model 2 Documentation and Comparison

`model2.py` enhances the predictive analysis started in `model1.py`. While the first model identifies `x4` as the single feature with the highest correlation to the target `y` and builds a simple linear regression model (`y = -1.22 * x4 + 8.75`), `model2.py` further advances it by selecting the top two most correlated features, `x4` and `x2`. It then constructs a multiple linear regression model using both of these predictors (`y = -1.26 * x4 + -0.84 * x2 + 15.75`). The primary advantage of this second model is its ability to capture more of the variability in the target variable by incorporating more relevant information. This typically results in a higher R-squared value, signifying that the two-variable model provides a better fit to the data and has greater explanatory power than the model with just one variable.

| Model  | R-squared |
| ------ | :-------: |
| model1 |   0.275   |
| model2 |   0.514   |

## How to Run

1. Ensure you have `Python` installed, along with the `pandas` and `scikit-learn` libraries.
2. Clone this repository, and navigate to `HW1` directory.
3. Execute the scripts from your terminal:

```
# To run the first model
python3 model1.py

# To run the second model
python3 model2.py
```
