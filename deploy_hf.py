import os
from huggingface_hub import HfApi

REPO_ID = "mynkey/staysense-airbnb-intelligence"
api = HfApi(token=os.environ["HF_TOKEN"])

# Upload project folders & cloud artifacts
api.upload_folder(
    folder_path=".",
    repo_id=REPO_ID,
    repo_type="space",
    allow_patterns=[
        "packages.txt",
        "app/**",
        "src/**",
        "models/lgbm_price_model.joblib",
        "models/ml_metrics.json",
        "models/feature_importance.csv",
        "evals/eval_results.json",
        "data/cloud/airbnb_cloud.duckdb",
        "data/processed/rag/**",
    ],
    ignore_patterns=["**/__pycache__/**", "*.pyc", ".env"],
)

# Upload hf_app.py as app.py and requirements.cloud.txt as requirements.txt on the Space
api.upload_file(path_or_fileobj="hf_app.py", path_in_repo="app.py", repo_id=REPO_ID, repo_type="space")
api.upload_file(path_or_fileobj="requirements.cloud.txt", path_in_repo="requirements.txt", repo_id=REPO_ID, repo_type="space")

print(f"Uploaded! Watch your live build at: https://huggingface.co/spaces/{REPO_ID}")