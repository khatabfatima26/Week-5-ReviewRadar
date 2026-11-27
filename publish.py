"""Publish the fine-tuned model and the Gradio demo to the Hugging Face Hub.

Before running:
  1. pip install -r requirements.txt
  2. Create a WRITE token at https://huggingface.co/settings/tokens
  3. Run:  python publish.py     (it asks for the token the first time)

This uploads:
  models/transformer/  ->  https://huggingface.co/fateemah26/reviewradar-sentiment   (model + model card)
  app + src + examples ->  https://huggingface.co/spaces/fateemah26/ReviewRadar       (live demo)
"""
from pathlib import Path

from huggingface_hub import HfApi, get_token, login

USER = "fateemah26"
MODEL_REPO = f"{USER}/reviewradar-sentiment"
SPACE_REPO = f"{USER}/ReviewRadar"
ROOT = Path(__file__).resolve().parent


def main():
    if get_token() is None:
        login()                                   # paste your WRITE token when asked
    api = HfApi()
    print("Logged in as:", api.whoami()["name"])

    # 1) model + model card (models/transformer/README.md)
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=MODEL_REPO, repo_type="model",
                      folder_path=ROOT / "models" / "transformer",
                      commit_message="Upload fine-tuned ReviewRadar sentiment model")
    print(f"Model: https://huggingface.co/{MODEL_REPO}")

    # 2) Gradio Space (the app downloads the model from the Hub)
    api.create_repo(SPACE_REPO, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(repo_id=SPACE_REPO, repo_type="space", folder_path=ROOT,
                      allow_patterns=["app.py", "requirements.txt", "README.md",
                                      "src/*.py", "examples/*.csv"],
                      commit_message="Deploy ReviewRadar demo")
    print(f"Space: https://huggingface.co/spaces/{SPACE_REPO}  (first build takes a few minutes)")


if __name__ == "__main__":
    main()
