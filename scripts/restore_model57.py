"""Restore the exact selected adapter from a separately provided artifact folder."""
import argparse,hashlib,json
from pathlib import Path
from shutil import copy2
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--from-directory',required=True);args=parser.parse_args()
    target=ROOT/'models/model57';source=Path(args.from_directory).resolve()
    manifest=json.loads((target/'manifest.json').read_text(encoding='utf-8'))
    for name,h in manifest['adapter_files'].items():
        path=source/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=h:
            raise SystemExit('Missing or incorrect original57 artifact: '+name)
    for name in manifest['adapter_files']:
        if (source/name).resolve()!=(target/name).resolve():copy2(source/name,target/name)
    print('Original57 restored and hash-verified. Download the pinned base separately if missing.')
