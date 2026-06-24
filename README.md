# Multiple-Linear-Regression-Model
This program uses a real-world dataset (California Housing), introduces a standard machine learning workflow by splitting data into training and testing sets, and evaluates the model using industry-standard metrics.

# California Housing Price Predictor

An interactive Multiple Linear Regression project built in Python that analyzes economic data to predict median house values in California. It implements a full machine learning workflow, from data ingestion to train-test splitting, model training, and residual error visualization.

---

## Key Features

*   **Real-World Dataset:** Automatically fetches and processes the verified California Housing dataset.
*   **Multi-Variable Prediction:** Uses multiple core features simultaneously to ensure highly targeted calculations.
*   **Industry Standard Workflow:** Features an 80/20 data split for reliable model validation.
*   **Advanced Evaluation:** Automatically calculates and displays Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and the R-squared Variance Score.
*   **Error Diagnostic Visuals:** Generates an interactive Residual Plot to check model health instantly.

---

## The Tech Stack

| Library | Purpose |
| :--- | :--- |
| **NumPy** | Handling advanced matrix math and arrays |
| **Pandas** | Structuring and organizing dataset dataframes |
| **Scikit-Learn** | Training the regression algorithm and splitting data |
| **Matplotlib** | Generating the custom diagnostic graphics |

---

## How the Model Thinks

Instead of just checking a single factor, this model draws a multidimensional line of best fit across three key metrics based on the following formula:

$$y = \beta_0 + \beta_1(\text{MedInc}) + \beta_2(\text{HouseAge}) + \beta_3(\text{AveRooms}) + \epsilon$$

Where $\beta_0$ is the intercept, and the remaining $\beta$ values are the unique weights the model learns for each feature.

---

## Installation and Setup

Get this project up and running on your local machine in three steps:

### 1. Clone the Directory
Navigate to your project folder in your terminal:
```bash
cd /Users/akbarnawaz/ai-projects/Multiple-Linear-Regression-Model/