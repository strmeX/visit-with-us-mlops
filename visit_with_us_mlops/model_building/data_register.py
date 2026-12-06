import os
from huggingface_hub import HfApi, create_repo, whoami
from huggingface_hub.utils import RepositoryNotFoundError

def register_dataset():
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    hf_user = whoami(token=token)["name"]
    repo_id = f"{hf_user}/visit-with-us-tourism-data"
    repo_type = "dataset"

    try:
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
        print(f"Dataset repository '{repo_id}' already exists. Proceeding with upload...")
    except RepositoryNotFoundError:
        print(f"Creating public dataset repository '{repo_id}'...")
        create_repo(repo_id=repo_id, repo_type=repo_type, private=False, token=token)

    api.upload_folder(
        folder_path="visit_with_us_mlops/data",
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message="Register raw Wellness Tourism dataset"
    )
    print(f"Raw dataset successfully uploaded to https://huggingface.co/datasets/{repo_id}")

if __name__ == "__main__":
    register_dataset()
