"""Explicitly download pinned semantic encoders, or verify their offline cache."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from absa.semantic_embeddings import MODELS

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Allow downloading pinned files from Hugging Face')
    parser.add_argument('--comparison',action='store_true',help='Include the E5 calibration candidate')
    args=parser.parse_args()
    from huggingface_hub import snapshot_download
    selected=json.loads((ROOT/'configs/semantic_grouping.json').read_text())['encoder']
    for model_id,options in MODELS.items():
        if model_id!=selected and not args.comparison:continue
        path=snapshot_download(model_id,revision=options['revision'],local_files_only=not args.download)
        print(model_id,path)
