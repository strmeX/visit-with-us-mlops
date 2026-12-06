import os
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, whoami

def prepare_data():
    # 1. Authenticate with Hugging Face using the environment token
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    hf_user = whoami(token=token)["name"]
    dataset_repo = f"{hf_user}/visit-with-us-tourism-data"

    # 2. Load raw dataset directly from Hugging Face Hub
    df = pd.read_csv(f"hf://datasets/{dataset_repo}/tourism.csv")
    print(f"Loaded raw dataset from {dataset_repo} with shape: {df.shape}")

    # 3. Drop non-predictive identifier columns
    drop_cols = [col for col in ["Unnamed: 0", "CustomerID"] if col in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # 4. Standardize categorical text values and fix known typos
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # 5. Feature Engineering: per-person income for the traveling group
    # Avoid division by zero by replacing 0 with 1 if any exist
    df["IncomePerPerson"] = df["MonthlyIncome"] / df["NumberOfPersonVisiting"].replace(0, 1)

    # 6. Separate features (X) and target (y)
    # Note: Imputation, scaling, and one-hot encoding will be handled inside the
    # scikit-learn Pipeline during training to prevent data leakage.
    target_col = "ProdTaken"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 7. Stratified 80/20 train-test split to preserve target class ratio
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train shape: {Xtrain.shape}, Test shape: {Xtest.shape}")

    # 8. Save splits locally and upload them back to Hugging Face Datasets
    output_dir = "visit_with_us_mlops/data"
    os.makedirs(output_dir, exist_ok=True)

    splits = {
        "Xtrain.csv": Xtrain,
        "Xtest.csv": Xtest,
        "ytrain.csv": ytrain,
        "ytest.csv": ytest,
    }

    for filename, data in splits.items():
        local_path = os.path.join(output_dir, filename)
        data.to_csv(local_path, index=False)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=filename,
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload prepared split: {filename}"
        )

    print(f"All train/test splits uploaded successfully to {dataset_repo}.")

if __name__ == "__main__":
    prepare_data()
