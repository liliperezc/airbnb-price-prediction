# Predicting Airbnb Listing Prices with MLflow and AWS S3

## 1. Project Overview

This project develops a machine learning workflow to predict Airbnb nightly listing prices in New York City using property characteristics, geographical information, host activity, reviews, and availability.

The project integrates AWS S3 for data storage and retrieval, Python for data analysis and machine learning, and MLflow for experiment tracking, model evaluation, and model registration.

The main objective is to build a reproducible machine learning workflow, compare different regression approaches, and register the best-performing model for future inference.

## 2. Project Objectives

- Retrieve the original dataset from AWS S3 using Boto3.
- Perform exploratory data analysis and data cleaning.
- Identify and analyze outliers and skewed distributions.
- Create meaningful features to support price prediction.
- Train and compare multiple regression models.
- Evaluate the impact of logarithmic target transformation.
- Track model parameters, metrics, and artifacts using MLflow.
- Register and validate the best-performing model.

## 3. Technologies Used

| Technology             | Purpose                                |
| ---------------------- | -------------------------------------- |
| Python 3.14.2          | Programming language                   |
| AWS S3                 | Raw dataset storage                    |
| Boto3                  | AWS S3 integration                     |
| Pandas                 | Data manipulation and analysis         |
| NumPy                  | Numerical operations                   |
| Matplotlib and Seaborn | Data visualization                     |
| Scikit-learn           | Preprocessing and machine learning     |
| MLflow                 | Experiment tracking and model registry |
| SQLite                 | Local MLflow backend storage           |
| Skops                  | Model serialization                    |
| Jupyter Notebook       | Development and experimentation        |
| Git and GitHub         | Version control                        |

## 4. Dataset

The project uses the Airbnb New York City 2019 dataset (AB_NYC_2019), which contains information about Airbnb listings across the five boroughs of New York City.

| Dataset characteristic |  Value |
| ---------------------- | -----: |
| Original records       | 48,895 |
| Original columns       |     16 |
| Records after cleaning | 48,884 |
| Final columns          |     13 |
| Predictor variables    |     12 |
| Target variable        |  price |
| Target currency        |    USD |

The original dataset is stored in AWS S3 and retrieved programmatically using Boto3.

The dataset is not included directly in the GitHub repository.

## 5. Project Workflow

The project is organized into four sequential notebooks.

### 5.1. Data Access

**Notebook:** `Notebooks/01_data_access.ipynb`

- Configure AWS environment variables.
- Establish a connection to AWS S3 using Boto3.
- Retrieve the original CSV dataset.
- Save a local copy for subsequent processing.

### 5.2. Exploratory Data Analysis and Preprocessing

**Notebook:** `Notebooks/02_eda_preprocessing.ipynb`

The following data preparation steps were performed:

- Analysis of dataset structure and descriptive statistics.
- Identification of missing values and duplicate records.
- Replacement of missing monthly review values with zero for listings without reviews.
- Removal of unnecessary identifiers and descriptive columns.
- Removal of 11 listings with zero prices.
- Analysis of outliers using the Interquartile Range (IQR) method.
- Evaluation of logarithmic transformations for highly skewed variables.
- Creation of additional features.

#### Outlier Treatment

Statistical outliers were analyzed rather than automatically removed.

Removing all observations identified as outliers across the evaluated variables would have eliminated approximately 39.24% of the cleaned dataset.

Therefore, potentially valid extreme observations were retained to preserve information about different property types and market conditions.

#### Target Transformation

The original price distribution was highly right-skewed.

| Distribution          | Skewness |
| --------------------- | -------: |
| Original price        |  19.1190 |
| Log-transformed price |   0.6294 |

The log1p transformation substantially reduced price skewness and was evaluated during model training.

#### Feature Engineering

Three additional features were created:

| Feature               | Description                                        |
| --------------------- | -------------------------------------------------- |
| availability_rate     | Annual availability divided by 365                 |
| has_reviews           | Indicates whether a listing has received reviews   |
| is_multi_listing_host | Indicates whether a host manages multiple listings |

The original availability_365 variable was removed after creating availability_rate to avoid redundant information.

### 5.3. Model Training and Evaluation

**Notebook:** `Notebooks/03_model_training.ipynb`

The cleaned dataset was divided into training, validation, and test sets.

| Dataset    | Percentage | Records |
| ---------- | ---------: | ------: |
| Training   |        70% |  34,218 |
| Validation |        15% |   7,333 |
| Test       |        15% |   7,333 |

A random state of 42 was used to support reproducibility.

#### Preprocessing Pipeline

A Scikit-learn ColumnTransformer was used to apply different transformations according to the feature type.

- Numerical features: median imputation and standard scaling.
- Categorical features: most frequent imputation and one-hot encoding.
- Binary features: passed through without additional transformations.

The preprocessing components were fitted using the training dataset and applied to the validation and test datasets.

The preprocessing pipeline transformed the 12 original predictor variables into 233 model input features.

#### Machine Learning Models

Three regression algorithms were evaluated across five experimental configurations:

1. Dummy Regressor — baseline.
2. Linear Regression.
3. Linear Regression with log-transformed target.
4. Random Forest.
5. Random Forest with log-transformed target.

The logarithmic target transformation was implemented using TransformedTargetRegressor, allowing predictions to be automatically converted back into USD.

### 5.4. Model Registration and Inference

**Notebook:** `Notebooks/04_model_registry.ipynb`

The best-performing model was retrieved from MLflow and registered in the Model Registry.

| Component             | Value                   |
| --------------------- | ----------------------- |
| Registered model      | Airbnb_Price_Prediction |
| Initial version       | 1                       |
| Alias                 | champion                |
| Algorithm             | Random Forest Regressor |
| Target transformation | log1p                   |

A hypothetical Airbnb listing is used to demonstrate model loading and inference without retraining or accessing the original dataset.

## 6. Model Evaluation

The following metrics were used to evaluate model performance:

- **MAE:** Average absolute difference between actual and predicted prices.
- **RMSE:** Prediction error that penalizes larger errors more heavily.
- **R²:** Measures the proportion of target variability explained by the model.

RMSE was selected as the primary model selection metric.

### 6.1. Validation Results

| Model                                |       MAE (USD) |       RMSE (USD) |              R² |
| ------------------------------------ | --------------: | ---------------: | ---------------: |
| Dummy Regressor                      |           91.42 |           191.05 |          -0.0004 |
| Linear Regression                    |           70.86 |           173.57 |           0.1743 |
| Linear Regression + Log Target       |           58.95 |           174.48 |           0.1657 |
| Random Forest                        |           65.19 |           181.71 |           0.0950 |
| **Random Forest + Log Target** | **54.79** | **161.67** | **0.2837** |

Random Forest with a log-transformed target achieved the best performance across all three validation metrics.

Compared with the baseline model, it reduced MAE by approximately 40.07% and RMSE by 15.38%.

### 6.2. Best Model Configuration

| Parameter             | Value                 |
| --------------------- | --------------------- |
| model_type            | RandomForestRegressor |
| n_estimators          | 100                   |
| max_depth             | 15                    |
| random_state          | 42                    |
| n_jobs                | -1                    |
| target_transformation | log1p                 |
| preprocessing         | standard              |

### 6.3. Final Test Results

The selected model was evaluated using the independent test dataset.

| Metric     | Validation |   Test |
| ---------- | ---------: | -----: |
| MAE (USD)  |      54.79 |  54.54 |
| RMSE (USD) |     161.67 | 174.75 |
| R²        |     0.2837 | 0.2344 |

The model maintained a similar MAE across the validation and test datasets. However, test RMSE increased, indicating sensitivity to large prediction errors.

No negative price predictions were generated on the test dataset.

### 6.4. Key Findings

- Logarithmic target transformation reduced MAE for both Linear Regression and Random Forest.
- Random Forest with the original target showed a substantial performance gap between training and validation.
- Random Forest with a log-transformed target achieved the strongest validation performance.
- The selected model continued to underestimate extremely expensive listings.
- Approximately 83.08% of the total squared test error was concentrated in the highest 1% of squared prediction errors.

These findings demonstrate the importance of evaluating multiple metrics rather than relying on a single performance indicator.

## 7. MLflow Experiment Tracking

MLflow was used to record model parameters, evaluation metrics, prediction visualizations, and serialized models.


### 7.1. Experiment Runs

The five experimental configurations were tracked and compared using MLflow.

![MLflow Experiments](Screenshots/mlflow_experiments.png)

### 7.2. Model Performance Comparison

The models were compared using MAE, RMSE, and R².

![Model Comparison](Screenshots/mlflow_metrics.png)

### 7.3. Best Model Parameters

![Best Model Parameters](Screenshots/mlflow_best_model_parameters.png)

### 7.4. Best Model Metrics

![Best Model Metrics](Screenshots/mlflow_best_model_metrics.png)

### 7.5. Model Artifacts

Prediction visualizations, evaluation results, and serialized models were stored using MLflow.

![Model Artifacts](Screenshots/mlflow_artifacts.png)

### 7.6. Model Registry

The best-performing model was registered and assigned the `champion` alias for future inference.

![Model Registry](Screenshots/mlflow_registry.png)


## 8. Repository Structure

```text
airbnb-price-prediction/
├── Notebooks/
│   ├── 01_data_access.ipynb
│   ├── 02_eda_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_registry.ipynb
├── Screenshots/
│   ├── mlflow_experiments.png
│   ├── mlflow_metrics.png
│   ├── mlflow_best_model_parameters.png
│   ├── mlflow_best_model_metrics.png
│   ├── mlflow_artifacts.png
│   └── mlflow_registry.png
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Local datasets, virtual environments, AWS credentials,
MLflow databases, and generated model artifacts are excluded
from version control.


## 9. Setup and Execution Instructions

### 9.1. Prerequisites

- Python 3.14.2
- Git
- AWS account with access to an S3 bucket
- Configured AWS credentials
- VS Code or Jupyter Notebook

### 9.2. Clone the Repository

```bash
git clone https://github.com/liliperezc/airbnb-price-prediction.git
cd airbnb-price-prediction
```

### 9.3. Create and Activate a Virtual Environment

The following commands are intended for Windows PowerShell.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 9.4. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```powershell
python -m pip check
```

### 9.5. Configure AWS S3

Use the Airbnb New York City 2019 dataset (AB_NYC_2019) provided by the instructor and upload the original CSV file to an accessible AWS S3 bucket.

The AWS identity must have permission to retrieve the dataset using the `s3:GetObject` action.

Configure an AWS credentials profile using the standard AWS credentials file located outside the project directory:

```text
C:\Users\<username>\.aws\credentials
```

Create the local environment configuration file:

```powershell
Copy-Item .env.example .env
```

Update the `.env` file with your own AWS configuration:

```env
AWS_PROFILE=your-aws-profile
AWS_DEFAULT_REGION=your-aws-region
S3_BUCKET_NAME=your-bucket-name
S3_FILE_KEY=raw_data/listings.csv
```

The S3 file key must match the actual location of the dataset
inside the bucket.

AWS credentials and the `.env` file must not be committed
to GitHub.

### 9.6. Start the MLflow Tracking Server

From the project root directory, with the virtual environment
activated, execute:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Open the MLflow interface:

http://127.0.0.1:5000

Keep the MLflow server running while executing the notebooks.

The SQLite database and model artifacts are generated locally.

### 9.7. Execute the Notebooks

Open the project in VS Code and select the Python kernel
associated with the `.venv` virtual environment.

Execute the notebooks sequentially:

| Order | Notebook                   | Purpose                              |
| ----: | -------------------------- | ------------------------------------ |
|     1 | 01_data_access.ipynb       | Retrieve the dataset from AWS S3     |
|     2 | 02_eda_preprocessing.ipynb | Clean and prepare the dataset        |
|     3 | 03_model_training.ipynb    | Train, evaluate, and track models    |
|     4 | 04_model_registry.ipynb    | Register and validate the best model |

The notebook working directory must be the `Notebooks/`
directory because relative project paths are resolved from
its parent directory.

The raw and processed data directories are created
automatically during notebook execution.

### 9.8. Verify the Results

After executing all notebooks, verify that:

- The original dataset was successfully retrieved from AWS S3.
- The processed dataset contains 48,884 records.
- All five model experiments appear in MLflow.
- Random Forest with a log-transformed target is selected
  as the best-performing model.
- The model is registered as `Airbnb_Price_Prediction`.
- The registered model has the `champion` alias.
- A prediction is successfully generated for a new listing.

## 10. Reproducibility Verification

The complete project was tested in a separate directory using a newly created virtual environment, Python 3.14.2, and the
dependencies specified in `requirements.txt`.

The reproducibility test included:

- Installing all dependencies from scratch.
- Retrieving the original dataset from AWS S3.
- Executing all four notebooks sequentially.
- Training and logging the five model experiments.
- Selecting the best model based on validation RMSE.
- Registering and loading the best model using MLflow.
- Generating a prediction for a hypothetical new listing.

All validation and test metrics matched the original results to four decimal places.

| Dataset    | MAE (USD) | RMSE (USD) |    R² |
| ---------- | --------: | ---------: | -----: |
| Validation |   54.7858 |   161.6686 | 0.2837 |
| Test       |   54.5435 |   174.7493 | 0.2344 |

The registered model was successfully retrieved using the `champion` alias and generated a predicted nightly price
of $315.72 for a hypothetical Airbnb listing.

An independent MLflow server running on port 5001 was used to isolate the reproducibility test from the original
experiment environment.

These results demonstrate that the end-to-end workflow can be reproduced without relying on previously generated
datasets, trained models, or hardcoded MLflow run IDs.

## 11. Limitations and Future Improvements

### Limitations

- The dataset contains Airbnb listings from New York City in 2019, which may not reflect current market conditions.
- The best model achieved a test R² of 0.2344, indicating limited explanatory power.
- The model tends to underestimate extremely expensive listings.
- Approximately 83.08% of the total squared test error is concentrated in the top 1% of prediction errors.
- Important pricing factors, such as property size, amenities, number of bedrooms, and seasonal demand,
  are not available in the dataset.
- Only three regression algorithms and five experimental configurations were evaluated.

### Future Improvements

- Incorporate more recent Airbnb data.
- Include additional property and location features.
- Apply hyperparameter tuning and cross-validation.
- Explore additional models such as XGBoost and LightGBM.
- Investigate alternative approaches to improve predictions
  for high-priced listings.
- Automate the data preprocessing and model training workflow.


## 12. Conclusion

This project successfully implemented a reproducible machine learning workflow integrating AWS S3, Scikit-learn, and MLflow.

Random Forest with a log-transformed target achieved the best validation performance, reducing MAE by approximately 40.07% and RMSE by 15.38% compared with the baseline model.

Although the model remains sensitive to extremely expensive listings, the project demonstrates the importance of data
preprocessing, experiment tracking, model comparison, reproducibility, and model registration in machine learning
workflows.
