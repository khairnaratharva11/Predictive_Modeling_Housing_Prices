# California Housing Price Prediction: Ensemble Regression

## 📌 Overview
This repository demonstrates a structured, incremental approach to solving a regression problem using the California Housing dataset. The project walks through initial data preparation, establishing a baseline with a single Decision Tree Regressor, and subsequently improving predictive performance using powerful ensemble learning methods (Bagging and Gradient Boosting). 

## 📊 The Dataset
The project utilizes the `fetch_california_housing` dataset from Scikit-Learn. The target variable is the median house value for California districts, predicted based on features such as median income, housing age, average rooms, population, and geographical coordinates.

## 🚀 Incremental Approach & Project Structure
The repository is designed to be explored sequentially, showcasing the evolution of the regression models:

* **`CaliforniaHousingDataPreperation.py`:** The initialization step. This script fetches the raw dataset from Scikit-Learn, converts it into a structured Pandas DataFrame, and saves it locally as `california_housing.csv` for the models to utilize.
* **`IndividualRegressionCalifornia.py`:** Establishes the baseline model. It loads the CSV, splits the data, and trains a single `DecisionTreeRegressor`. It evaluates the model using Mean Squared Error (MSE) and R-squared ($R^2$) metrics.
* **`BaggingRegressionCalifornia.py`:** Introduces the first ensemble technique. This script uses a `BaggingRegressor` with the Decision Tree as its base estimator, demonstrating how aggregating multiple models can reduce variance and improve regression accuracy.
* **`BoostingRegressionCalifornia.py`:** Implements advanced boosting using a `GradientBoostingRegressor`. This script showcases how a sequential ensemble approach, where each tree corrects the errors of the previous ones, impacts the final predictive performance.

## 🛠️ Technologies Used
* **Language:** Python 3
* **Data Manipulation:** Pandas
* **Machine Learning:** Scikit-Learn (Decision Trees, Bagging, Gradient Boosting, metrics)

## ⚙️ How to Run
1. Clone the repository to your local machine.
2. Ensure you have the required libraries installed: `pip install pandas scikit-learn`.
3. First, run the data preparation script to generate the `california_housing.csv` file:
   ```bash
   python CaliforniaHousingDataPreperation.py
