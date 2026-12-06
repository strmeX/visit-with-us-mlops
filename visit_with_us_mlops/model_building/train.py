import os
import time
import joblib
import requests
import warnings
import mlflow
import mlflow.sklearn
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from huggingface_hub import HfApi, create_repo, whoami
from huggingface_hub.utils import RepositoryNotFoundError

warnings.filterwarnings("ignore")

def evaluate_model(model, X, y):
    """Compute standard classification metrics on the provided dataset."""
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_proba),
    }

def train_and_register():
    # 1. Authenticate with Hugging Face
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    hf_user = whoami(token=token)["name"]
    dataset_repo = f"{hf_user}/visit-with-us-tourism-data"
    model_repo = f"{hf_user}/visit-with-us-wellness-model"
    model_filename = "best_wellness_model.joblib"

    # 2. Configure MLflow tracking (connect to local server if running, else file store)
    mlflow_connected = False
    for _ in range(15):
        try:
            requests.get("http://localhost:5000", timeout=2)
            mlflow_connected = True
            break
        except Exception:
            time.sleep(1)

    if mlflow_connected:
        mlflow.set_tracking_uri("http://localhost:5000")
        print("Connected to MLflow server at http://localhost:5000")
    else:
        mlflow.set_tracking_uri("file:./mlruns")
        print("MLflow server unreachable; logging to local ./mlruns directory.")

    mlflow.set_experiment("visit-with-us-wellness-prediction")

    # 3. Load prepared train/test splits from Hugging Face Datasets
    Xtrain = pd.read_csv(f"hf://datasets/{dataset_repo}/Xtrain.csv")
    Xtest = pd.read_csv(f"hf://datasets/{dataset_repo}/Xtest.csv")
    ytrain = pd.read_csv(f"hf://datasets/{dataset_repo}/ytrain.csv").squeeze()
    ytest = pd.read_csv(f"hf://datasets/{dataset_repo}/ytest.csv").squeeze()

    numeric_features = [
        "Age", "CityTier", "NumberOfPersonVisiting", "PreferredPropertyStar",
        "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting",
        "MonthlyIncome", "PitchSatisfactionScore", "NumberOfFollowups",
        "DurationOfPitch", "IncomePerPerson"
    ]
    categorical_features = [
        "TypeofContact", "Occupation", "Gender",
        "MaritalStatus", "Designation", "ProductPitched"
    ]

    # 4. Build preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Compute imbalance ratio for boosting models
    pos_weight = float((ytrain == 0).sum() / (ytrain == 1).sum())

    # 5. Define candidate models and hyperparameter grids
    models_and_grids = {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            {
                "classifier__max_depth": [6, 10, 15],
                "classifier__min_samples_split": [2, 5, 10]
            }
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42, class_weight="balanced"),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [12, None],
                "classifier__min_samples_leaf": [1, 2]
            }
        ),
        "LightGBM": (
            lgb.LGBMClassifier(random_state=42, scale_pos_weight=pos_weight, verbose=-1),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [4, 6],
                "classifier__learning_rate": [0.05, 0.1]
            }
        ),
        "XGBoost": (
            xgb.XGBClassifier(random_state=42, eval_metric="logloss", scale_pos_weight=pos_weight),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [4, 6],
                "classifier__learning_rate": [0.05, 0.1]
            }
        ),
    }

    # 6. Train, tune, and log each model in MLflow
    comparison_rows = []
    best_model_name = None
    best_model_pipeline = None
    best_test_f1 = -1.0

    for name, (estimator, param_grid) in models_and_grids.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator)
        ])

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=3,
            scoring="f1",
            n_jobs=-1
        )

        with mlflow.start_run(run_name=name):
            grid_search.fit(Xtrain, ytrain)

            # Log each hyperparameter combination as a nested run
            for idx, params in enumerate(grid_search.cv_results_["params"]):
                with mlflow.start_run(run_name=f"{name}_trial_{idx}", nested=True):
                    mlflow.log_params(params)
                    mlflow.log_metric("cv_mean_f1", grid_search.cv_results_["mean_test_score"][idx])

            best_est = grid_search.best_estimator_
            train_metrics = evaluate_model(best_est, Xtrain, ytrain)
            test_metrics = evaluate_model(best_est, Xtest, ytest)

            # Log best parameters, metrics, and model artifact (cloudpickle avoids skops trust error)
            mlflow.log_params(grid_search.best_params_)
            mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            mlflow.sklearn.log_model(best_est, name="model", serialization_format="cloudpickle")

            comparison_rows.append({
                "Model": name,
                **{f"Test_{k.capitalize()}": round(v, 4) for k, v in test_metrics.items()}
            })
            print(f"[{name}] Best Params: {grid_search.best_params_} | Test F1: {test_metrics['f1']:.4f}")

            if test_metrics["f1"] > best_test_f1:
                best_test_f1 = test_metrics["f1"]
                best_model_name = name
                best_model_pipeline = best_est

    # 7. Print summary table
    summary_df = pd.DataFrame(comparison_rows).sort_values(by="Test_F1", ascending=False)
    print("\n=== Test Set Model Comparison ===")
    print(summary_df.to_string(index=False))
    print(f"\nSelected Best Model: {best_model_name} (Test F1 = {best_test_f1:.4f})")

    # 8. Save and register the best model to Hugging Face Model Hub
    joblib.dump(best_model_pipeline, model_filename)
    try:
        api.repo_info(repo_id=model_repo, repo_type="model")
        print(f"Model repository '{model_repo}' already exists. Uploading new version...")
    except RepositoryNotFoundError:
        print(f"Creating public model repository '{model_repo}'...")
        create_repo(repo_id=model_repo, repo_type="model", private=False, token=token)

    api.upload_file(
        path_or_fileobj=model_filename,
        path_in_repo=model_filename,
        repo_id=model_repo,
        repo_type="model",
        commit_message=f"Register best model: {best_model_name} (F1={best_test_f1:.4f})"
    )
    print(f"Best model registered at https://huggingface.co/{model_repo}")

if __name__ == "__main__":
    train_and_register()
