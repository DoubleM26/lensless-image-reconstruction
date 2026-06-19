from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mishgun100/lensless-reconstruction-checkpoints",
    repo_type="model",
    local_dir="checkpoints",
)
