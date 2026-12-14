"""Start STRIDEN, or run the selected model57 explicitly."""
from pathlib import Path
import argparse
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='model':
        from absa.model57 import main
        raise SystemExit(main(sys.argv[2:]))
    parser=argparse.ArgumentParser(description='STRIDEN local sports storefront')
    parser.add_argument('--port',type=int,default=8001);args=parser.parse_args()
    python=ROOT/'storefront/.venv/Scripts/python.exe'
    if not python.exists():raise SystemExit('Run storefront/run.ps1 first to install the separate Django environment.')
    raise SystemExit(subprocess.call([str(python),str(ROOT/'storefront/manage.py'),'runserver',f'127.0.0.1:{args.port}','--noreload'],cwd=ROOT/'storefront'))
