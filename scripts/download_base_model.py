"""Explicit pinned base download for a new GitHub checkout. Never downloads adapters."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    from huggingface_hub import snapshot_download
    from absa.config import TrainingConfig
    cfg=TrainingConfig()
    print(snapshot_download(cfg.base_model,revision=cfg.revision,cache_dir=cfg.cache_dir,
        allow_patterns=['*.json','*.safetensors','*.jinja','*.txt']))
