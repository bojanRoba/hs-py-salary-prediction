import os
import requests
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error as mape


def stage_1(df: pd.DataFrame):
    """Build the simplest linear model — it will include:
     salary as a dependent variable and the player's rating as the only predictor"""

    # Make X a DataFrame with a predictor rating, and y a series with a target salary;
    X, y = df[['rating']], df['salary'] # X as DataFrame (2D), y as Series (1D)

    # Split predictor and target into training and test sets. Use test_size=0.3 and random_state=100 parameters;
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=100)

    # Fit the linear regression model with the following formula on the training data: salary ∼ rating.
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict a salary with the fitted model on test data and calculate the MAPE;
    y_pred = model.predict(X_test)
    model_mape = round(mape(y_test, y_pred), 5)

    # Print three float numbers: the model intercept, the slope, and the MAPE
    # rounded to five decimal places and separated by whitespace.
    model_intercept = round(model.intercept_, 5).item()
    model_slope = round(model.coef_[0], 5).item()

    print(model_intercept, model_slope, model_mape)


def stage_2(df: pd.DataFrame):
    """Build the simplest linear model — it will include: salary as a dependent variable, and
     the player's rating as the only predictor. This time let's try to raise the rating by several degrees,
     and see whether it improves the score."""

    # Make X a DataFrame with a predictor rating, and y a series with a target salary;
    X, y = df[['rating']], df['salary'] # X as DataFrame (2D), y as Series (1D)

    mape_scores = list()
    for n in [2, 3, 4]:

        # Raise predictor to the power of 2, 3, 4.
        X_n = X ** n

        # Split predictor and target into training and test sets. Use test_size=0.3 and random_state=100 parameters;
        X_train, X_test, y_train, y_test = train_test_split(X_n, y, test_size=0.3, random_state=100)

        # Fit the linear regression model with the following formula on the training data: salary ∼ rating.
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predict a salary with the fitted model on test data and calculate the MAPE;
        y_pred = model.predict(X_test)
        model_mape = round(mape(y_test, y_pred), 5)

        # Print three float numbers: the model intercept, the slope, and the MAPE
        # rounded to five decimal places and separated by whitespace.
        model_intercept = round(model.intercept_, 5).item()
        model_slope = round(model.coef_[0], 5).item()

        mape_scores.append(model_mape)

    print(min(mape_scores))


def stage_3(df: pd.DataFrame):
    """Build Linear regression model with all independent variables"""

    # Make X a DataFrame with all independent variables as predictors, and y a series with a target salary;
    X, y = df.drop('salary', axis=1), df['salary'] # X as DataFrame (2D), y as Series (1D)

    # Split predictor and target into training and test sets. Use test_size=0.3 and random_state=100 parameters;
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=100)

    # Fit the model predicting "salary", based on all other variables.
    model = LinearRegression()
    model.fit(X_train, y_train)

    for i in range(len(model.coef_)):
        print(model.coef_[i], end=', ')


def stage_4(df: pd.DataFrame):
    """Test for multicollinearity and variables selection"""

    # Make X a DataFrame with all independent variables as predictors, and y a series with a target salary;
    X, y = df.drop('salary', axis=1), df['salary'] # X as DataFrame (2D), y as Series (1D)

    mape_scores = list()
    for drops in ['rating', 'age', 'experience', ['rating', 'age'], ['rating', 'experience'], ['age', 'experience']]:

        # Split predictor and target into training and test sets. Use test_size=0.3 and random_state=100 parameters;
        X_train, X_test, y_train, y_test = train_test_split(X.drop(drops, axis=1), y, test_size=0.3, random_state=100)

        # Fit the model predicting "salary", based on all other variables.
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predict a salary with the fitted model on test data and calculate the MAPE;
        y_pred = model.predict(X_test)
        model_mape = round(mape(y_test, y_pred), 5)
        mape_scores.append(model_mape)

    print(min(mape_scores))
    print(mape_scores)


def stage_5(df: pd.DataFrame):
    """Deal with negative predictions"""

    # Make X a DataFrame with all independent variables as predictors, and y a series with a target salary;
    X, y = df.drop(['age', 'salary', 'experience'], axis=1), df['salary']  # X as DataFrame (2D), y as Series (1D)

    # Split predictor and target into training and test sets. Use test_size=0.3 and random_state=100 parameters;
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=100)

    # Fit the model predicting "salary", based on all other variables.
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict a salary with the fitted model on test data and calculate the MAPE;
    y_pred = model.predict(X_test)
    y_pred[y_pred < 0] = 0
    model_mape = round(mape(y_test, y_pred), 5)

    mape_scores = list()
    mape_scores.append(model_mape)

    y_pred[y_pred == 0] = y_train.median()
    model_mape = round(mape(y_test, y_pred), 5)
    mape_scores.append(model_mape)

    print(min(mape_scores))

if __name__ == '__main__':
    # checking ../Data directory presence
    if not os.path.exists('../Data'):
        os.mkdir('../Data')

    # download data if it is unavailable
    if 'data.csv' not in os.listdir('../Data'):
        url = "https://www.dropbox.com/s/3cml50uv7zm46ly/data.csv?dl=1"
        r = requests.get(url, allow_redirects=True)
        open('../Data/data.csv', 'wb').write(r.content)

    # read data
    data = pd.read_csv('../Data/data.csv')

    # write your code here
    stage_5(data)