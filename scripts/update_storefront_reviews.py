"""Import source star ratings without touching training or generating reviews.

The store uses bounded, deduplicated source excerpts; displayed counts equal
the actual imported rows, never a fabricated marketplace total.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import html
import json
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[1]
STORE=ROOT/'storefront'
SOURCE=STORE/'review_sources'
REVISION='2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e'
BASE=f'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{REVISION}/raw/review_categories/'


def clean(text):
    return html.unescape(re.sub(r'<br\s*/?>','\n',text,flags=re.I)).strip()


def collect(category,products,max_rows):
    import requests
    out=SOURCE/(category+'.json');url=BASE+category+'.jsonl'
    if out.exists():
        cached=json.loads(out.read_text(encoding='utf-8'))
        if cached.get('source_revision')==REVISION and cached.get('max_rows')==max_rows and set(cached['products'])==products:
            return cached
    found={p:[] for p in products};seen={p:set() for p in products};start=time.perf_counter();size=0
    with requests.get(url,stream=True,timeout=(30,90),headers={'Accept-Encoding':'identity'}) as response:
        response.raise_for_status()
        for number,line in enumerate(response.iter_lines(chunk_size=1024*1024),1):
            size+=len(line)+1
            if line:
                raw=json.loads(line);asin=raw.get('parent_asin');rating=raw.get('rating')
                if asin in products and isinstance(rating,(int,float)) and not isinstance(rating,bool) and rating in (1,2,3,4,5) and isinstance(raw.get('text'),str):
                    text=clean(raw['text']);key=' '.join(text.casefold().split())
                    letters=re.findall(r'[^\W\d_]',text);latin=re.findall('[A-Za-z]',text)
                    if 10<=len(text)<=6000 and len(latin)>=5 and len(latin)/max(1,len(letters))>=.94 and key not in seen[asin]:
                        seen[asin].add(key)
                        found[asin].append(dict(id=f'raw-{category}-{number}',text=text,rating=int(rating),
                            title=None,author=None,source_line=number,source_revision=REVISION,
                            source_category=category))
            if number%50000==0:
                print(category,'scanned',number,'MiB',round(size/2**20,1),'reviews',sum(map(len,found.values())),
                    'elapsed',round(time.perf_counter()-start,1),flush=True)
            if number>=max_rows:break
    payload=dict(source_url=url,source_revision=REVISION,max_rows=max_rows,scanned_rows=number,
        bytes_read=size,selection='First bounded source prefix; English-text screen; unique normalized text; valid source1..5 star ratings',
        products=found,counts={p:len(rs) for p,rs in found.items()})
    temporary=out.with_suffix('.json.tmp');temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temporary.replace(out)
    print(category,'COMPLETE',payload['counts'],flush=True)
    return payload


def apply_sources(catalog_path=STORE/'catalog.json'):
    catalog=json.loads(catalog_path.read_text(encoding='utf-8'));by={}
    sources=[]
    for path in sorted(SOURCE.glob('*.json')):
        source=json.loads(path.read_text(encoding='utf-8'))
        if 'source_revision' not in source or 'products' not in source:continue
        by.update(source['products']);sources.append(dict(path=str(path.relative_to(STORE)),sha256=sha256(path.read_bytes()).hexdigest(),
            source_url=source['source_url'],scanned_rows=source['scanned_rows']))
    for product in catalog['products']:
        reviews=by.get(product['id'])
        if not reviews:raise ValueError('No source-rated reviews for '+product['id'])
        product['reviews']=reviews;product['review_count']=len(reviews)
        product['rating']=round(sum(r['rating'] for r in reviews)/len(reviews),1)
    if len({p['review_count'] for p in catalog['products']})<2:raise ValueError('Expected naturally varying imported review counts')
    catalog['review_policy']='Actual source ratings and source texts; bounded English deduplicated excerpts, not complete marketplace totals'
    catalog['review_sources']=sources
    temporary=catalog_path.with_suffix('.json.tmp');temporary.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temporary.replace(catalog_path)
    print('CATALOG UPDATED',[(p['name'],p['review_count'],p['rating']) for p in catalog['products']],flush=True)
    return catalog


def main():
    SOURCE.mkdir(parents=True,exist_ok=True)
    catalog=json.loads((STORE/'catalog.json').read_text(encoding='utf-8'));ids={p['id'] for p in catalog['products']}
    plan=[('Sports_and_Outdoors',ids-{'B00XA01UQK'},500000),('Clothing_Shoes_and_Jewelry',{'B00XA01UQK'},100000)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(collect,*args) for args in plan]
        for future in futures:future.result()
    backup=SOURCE/'catalog_before_ratings.json'
    if not backup.exists():backup.write_bytes((STORE/'catalog.json').read_bytes())
    apply_sources()


if __name__=='__main__':main()
