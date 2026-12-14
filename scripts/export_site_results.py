"""Explicit batch model57 inference for the website. No automatic training."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--product',action='append',help='Exact product ASIN; repeat for several products')
    parser.add_argument('--limit',type=int,help='Optional per-product diagnostic limit; coverage is labelled partial')
    args=parser.parse_args()
    from absa.site_export import export_site
    print(json.dumps(export_site(args.product,args.limit),ensure_ascii=False,indent=2))
