"""Resolver modelos fijados por repositorio y revisión, sin rutas de un servidor concreto."""
from pathlib import Path
import os
RESOURCE_FILES={'Qwen/Qwen3-4B-Base':'qwen4b_resource.json','Qwen/Qwen3-8B-Base':'qwen8b_resource.json','Qwen/Qwen3-14B':'qwen14b_resource.json'}

def load_resource(config,local_root,dry_run=False):
    repo=config['model_name'];revision=config.get('revision')
    local_override=os.environ.get('ARXIV_MODEL_PATH')
    if local_override:
        path=Path(local_override).expanduser().resolve()
        if not path.is_dir():raise FileNotFoundError(path)
        return {'repo_id':repo,'revision':revision,'path':str(path)}
    if dry_run:return {'repo_id':repo,'revision':revision,'path':'<caché Hugging Face; no se descarga en dry-run>'}
    from huggingface_hub import snapshot_download
    cache=Path(local_root)/'cache/huggingface/hub'
    path=snapshot_download(repo_id=repo,revision=revision,cache_dir=cache,
                           local_files_only=os.environ.get('HF_HUB_OFFLINE','0')=='1')
    return {'repo_id':repo,'revision':revision,'path':path}
