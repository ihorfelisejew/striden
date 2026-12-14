"""Build the local store from real reviewed ASINs and download attributed media.

No ML imports, no GPU, no writes to the research corpus. Prices are explicit
prototype USD estimates. Run with --download to fetch public source images.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import sys
from pathlib import Path
from shutil import copy2

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
STORE=ROOT/'storefront'
MEDIA=STORE/'static/store/media'

# Metadata is intentionally short, neutral and derived from product titles.
PRODUCTS=[
 ('B09QV98XHT','and1-fantom-basketball','Fantom Basketball','AND1','court',19.00,
  'Take your game from the driveway to the indoor court with a full-size rubber basketball.',
  ['Official size 7 / 29.5 inches','Rubber cover','Deep-channel construction'],
  'https://i.ebayimg.com/images/g/JNYAAOSwoa1hxyZh/s-l1200.jpg',
  'https://www.ebay.com/itm/393823169170'),
 ('B00XA01UQK','skechers-equalizer-true-balance','Equalizer 2.0 True Balance','Skechers','movement',59.00,
  'An everyday lace-up sneaker with a knit upper and a flexible sole for time on your feet.',
  ['Lace-up design','Mesh and leather upper','Air-Cooled Memory Foam insole'],
  'https://m.media-amazon.com/images/I/71ZS1K7N6pL._AC_UL1500_.jpg',
  'https://huggingface.co/datasets/smartcat/Amazon_Clothing_Shoes_and_Jewelry_2023/viewer/default/train'),
 ('B00G44X9D6','marcy-utility-flat-bench','Utility Flat Bench SB-315','Marcy','training',89.00,
  'Build a versatile strength-training setup around a compact flat bench with a steel frame.',
  ['Model SB-315','High-density foam padding','600 lb combined weight capacity'],
  'https://media-www.canadiantire.ca/product/playing/exercise/exercise-equipment/3997788/marcy-flat-bench-sb-315-b13b5ef2-0914-497f-b1b6-717e21cbcf21.png?imdensity=1&imwidth=1244',
  'https://www.canadiantire.ca/en/pdp/marcy-sb-315-flat-utility-bench-for-weight-training-3997788p.html'),
 ('B01MU6VBOH','adidas-capitano-football','Capitano Football','adidas','court',24.00,
  'A machine-stitched football made for regular training sessions and casual games.',
  ['Machine-stitched panels','TPU cover','Butyl bladder'],
  'https://akn-barcin.a-cdn.akinoncloud.com/products/2020/01/13/115150/ba7536db-7e49-4fa9-9ffb-2f9d80bf141d.jpg',
  'https://www.barcin.com/adidas-capitano-futbol-topu-beyaz-turuncu-siyah/'),
 ('B000GC9ASU','tachikara-sensi-tec-volleyball','Sensi-Tec Volleyball','Tachikara','court',44.00,
  'A composite volleyball in powder blue, white and silver gray, designed for indoor play.',
  ['Model SV-5WSC','Sensi-Tec composite cover','Loose bladder construction'],
  'https://www.allvolleyball.com/cdn/shop/files/volleyballs-tachikara-SV5WSC-powder-blue-white-silver-gray1.jpg?v=1744990909&width=1214',
  'https://www.allvolleyball.com/products/tachikara-sv5wsc-3-color-volleyball'),
 ('B09MJKJYLQ','fit-simplify-resistance-bands','Resistance Loop Set','Fit Simplify','training',14.00,
  'Five compact loop bands with different resistance levels for warm-ups, mobility and home workouts.',
  ['Set of five latex loops','Colour-coded resistance levels','Carry bag and instruction guide'],
  'https://m.media-amazon.com/images/I/71jLXixbu7L.jpg',
  'https://www.allsportsoutlet.com/product/fit-simplify-resistance-loop-bands-set-with-instruction-guide-all-sports-outlet/'),
 ('B09BPDC4L2','head-speed-junior-racquet','Speed Junior Racquet','HEAD','racket',29.00,
  'A pre-strung junior racquet with a lightweight construction for young players learning the game.',
  ['Junior tennis racquet','Pre-strung','Head-light balance'],
  'https://m.media-amazon.com/images/I/61RC0g%2B8CfS.jpg',
  'https://snapklik.com/en-ca/product/head-speed-kids-tennis-racquet-beginners-pre-strung-head-light-balance-jr-racket-19-inch-green/09ZZ4P176XZ05'),
 ('B074TFG74X','senston-n80-badminton-racquet','N80 Graphite Racquet','Senston','racket',39.00,
  'A carbon-fiber badminton racquet with an isometric head and a carry bag for the journey to court.',
  ['N80 graphite model','Carbon-fiber frame','Carry bag included'],
  'https://i.ebayimg.com/images/g/dLcAAeSwS5JoucdM/s-l1200.jpg',
  'https://www.ebay.com/itm/357569672270'),
 ('B01IMPAKEA','mapol-table-tennis-set','4-Star Table Tennis Set','MAPOL','racket',29.00,
  'A two-player table tennis set with paddles, practice balls and a case to keep it together.',
  ['Two paddles','Seven-ply wooden blades','Carry case included'],
  'https://m.media-amazon.com/images/I/61d4epHO4VL._AC_SL3840_.jpg',
  'https://www.desertcart.in/products/32274338-mapol-4-star-professional-ping-pong-paddle-advanced-training-racket'),
 ('B0BYBKRLCY','mongoose-dolomite-fat-tire-bike','Dolomite Fat-Tire Bike','Mongoose','movement',449.00,
  'A steel-frame mountain bike with wide knobby tires for exploring beyond the paved route.',
  ['26-inch wheels','4-inch knobby tires','7-speed drivetrain and disc brakes'],
  'https://target.scene7.com/is/image/Target/GUEST_9a1fcd9a-457b-4613-8f8a-1da87a218b2f?fmt=jpg&wid=1200',
  'https://www.target.com/p/-/A-15666264'),
 ('B07WV3CDPS','g4free-pocket-yoga-leggings','High-Waist Pocket Leggings','G4Free','movement',28.00,
  'High-waist leggings with pockets for yoga, workouts and everyday movement.',
  ['High-rise waist','Stretch fabric','Side pockets'],
  'https://media.walkjogrun.net/wp-content/uploads/bfi_thumb/Screen-Shot-2020-04-20-at-10.55.16-AM-6ure77h24hxqgla4te1gqdqlb2y8bnp4tcr0c48ligd.png',
  'https://www.walkjogrun.net/best-workout-leggings-with-pockets/'),
 ('B089YH7QHL','goplus-superfit-folding-treadmill','Superfit 2-in-1 Treadmill','Goplus','training',299.00,
  'A folding treadmill that offers under-desk walking and upright running configurations for home use.',
  ['2.25 HP motor','Foldable handrail','Remote control and LED display'],
  'https://goplusus.com/cdn/shop/products/SP37913US-NY_535x.jpg?v=1693988532',
  'https://www.goplusus.com/products/goplus-2-in-1-under-desk-treadmill-2-25hp-superfit-folding-treadmill-with-touch-panel-control-treadmills-for-home-office'),
 ('B0C2Z2JZGB','yosuda-pro-magnetic-bike','PRO Magnetic Exercise Bike','YOSUDA','training',329.00,
  'Bring a cycling routine indoors with a magnetic-resistance stationary bike and an adjustable riding position.',
  ['Magnetic resistance','Adjustable seat and handlebar','LCD workout display'],
  'https://m.media-amazon.com/images/I/41VwU28dJOL.jpg',
  'https://katynel.com/magnetic-indoor-cycling-bike/'),
 ('B009QXP77I','sunny-compact-rowing-machine','Compact Hydraulic Rower','Sunny Health & Fitness','training',129.00,
  'A compact rowing machine with adjustable hydraulic resistance and a digital workout monitor.',
  ['Model SF-RW1205','12 resistance levels','Digital monitor and adjustable foot straps'],
  'https://m.media-amazon.com/images/I/71Xr8P3IOhL.jpg',
  'https://device.report/sunny/sf-rw1205'),
 ('B00224BE8O','sunny-air-walk-trainer','Air Walk Trainer','Sunny Health & Fitness','training',139.00,
  'A foldable air-walking trainer that combines arm and leg movement in a compact home setup.',
  ['Model SF-E902','30-inch stride','LCD monitor and foldable frame'],
  'https://sunnyhealthfitness.com/cdn/shop/files/sunny-health-fitness-ellipticals-air-walk-trainer-SF-E902-02_750x.jpg?v=1736462743',
  'https://sunnyhealthfitness.com/blogs/assembly-guides/sf-e902'),
]

LIFESTYLE=[
 ('hero-training.jpg','https://images.pexels.com/photos/841130/pexels-photo-841130.jpeg?auto=compress&cs=tinysrgb&w=2400',
  'https://www.pexels.com/photo/person-holding-barbell-841130/','Victor Freitas'),
 ('hero-court.jpg','https://images.unsplash.com/photo-1789978447824-cf920e193ad5?auto=format&fit=crop&fm=jpg&q=85&w=2400',
  'https://unsplash.com/photos/basketball-players-on-outdoor-night-court-n8wgIZxlM_o','Olya Brunelli'),
 ('hero-running.jpg','https://images.unsplash.com/photo-1744060204728-f68e434a3edf?auto=format&fit=crop&fm=jpg&q=85&w=2400',
  'https://unsplash.com/photos/a-runner-sprints-on-a-track-in-the-golden-sunlight-1-nuy7fD3fw','Jorge Alberto Vega Barrera'),
 ('collection-racket.jpg','https://images.unsplash.com/photo-1554068865-24cecd4e34b8?auto=format&fm=jpg&q=85&w=1600',
  'https://unsplash.com/','Unsplash contributor, photo-1554068865-24cecd4e34b8'),

]
SECONDARY=[
 ('B00G44X9D6','https://cdn.shopify.com/s/files/1/0742/4629/1692/files/Utility_Flat_Bench_Marcy_SB-315_-_Construction__01849.jpg','https://www.marcypro.com/products/utility-flat-bench-marcy-sb-315'),
 ('B074TFG74X','https://images-na.ssl-images-amazon.com/images/I/817nkCUkF-L.jpg','https://fado.vn/us/amazon/senston-n80-badminton-racket-carbon-fiber-badminton-racquet-single-professional-badminton-racket-5u-B00W3GEGP4.html'),
]
FONTS=[
 ('barlow-condensed-bold.ttf','https://fonts.gstatic.com/s/barlowcondensed/v13/HTxwL3I-JCGChYJ8VI-L6OO_au7B46r2_3E.ttf'),
 ('dm-sans-regular.ttf','https://fonts.gstatic.com/s/dmsans/v17/rP2tp2ywxg089UriI5-g4vlH9VoD8CmcqZG40F9JadbnoEwAopxhTg.ttf'),
 ('dm-sans-bold.ttf','https://fonts.gstatic.com/s/dmsans/v17/rP2tp2ywxg089UriI5-g4vlH9VoD8CmcqZG40F9JadbnoEwARZthTg.ttf'),
]


def get_assets(download=False):
    MEDIA.mkdir(parents=True,exist_ok=True)
    sources=[]
    for p in PRODUCTS:
        sources.append(dict(file='product-'+p[0]+'.jpg',url=p[-2],source_page=p[-1],
            type='product_photo',identity='Same named model/family; representative colour and size variant',
            rights='Retailer/manufacturer image; local academic prototype, commercial redistribution permission not established'))
    sources.extend(dict(file='product-'+asin+'-detail.jpg',url=url,source_page=page,type='product_photo',
        identity='Same named model/family, additional manufacturer product view',
        rights='Retailer/manufacturer image; local academic prototype, commercial redistribution permission not established') for asin,url,page in SECONDARY)
    sources.extend(dict(file=n,url=u,source_page=page,photographer=author,type='lifestyle',
        rights='Pexels License' if 'pexels.com' in u else 'Unsplash License',
        license_url='https://www.pexels.com/license/' if 'pexels.com' in u else 'https://unsplash.com/license') for n,u,page,author in LIFESTYLE)
    sources.extend(dict(file=n,url=u,source_page='https://fonts.google.com/',type='font',
        rights='Google Fonts open font distribution; see font family license before redistribution') for n,u in FONTS)
    def obtain(asset):
        path=MEDIA/asset['file']
        if download and not path.exists():
            import requests
            response=requests.get(asset['url'],timeout=40,headers={'User-Agent':'Mozilla/5.0'})
            response.raise_for_status()
            if asset['type']=='font':path.write_bytes(response.content)
            else:
                from PIL import Image,ImageOps
                original=ImageOps.exif_transpose(Image.open(BytesIO(response.content))).convert('RGBA')
                image=Image.new('RGB',original.size,'white');image.paste(original,mask=original.getchannel('A'))
                image.thumbnail((2400,2400) if asset['type']=='lifestyle' else (1400,1400))
                image.save(path,'JPEG',quality=90,optimize=True)
        if path.exists():
            asset['sha256']=sha256(path.read_bytes()).hexdigest();asset['bytes']=path.stat().st_size
            if asset['type']!='font':
                from PIL import Image
                with Image.open(path) as im:asset['dimensions']=list(im.size)
            print('OK',asset['file'],asset['bytes'],flush=True)
        else:print('MISSING',asset['file'],flush=True)
        return asset
    if download:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(obtain,a) for a in sources]
            errors=[]
            for future in futures:
                try:future.result()
                except Exception as error:errors.append(str(error));print('DOWNLOAD ERROR',str(error),flush=True)
        if errors:print('Some downloads failed; inspect source manifest.',flush=True)
    else:
        for asset in sources:obtain(asset)
    # Separate collection assets so front-end can independently crop layouts.
    for slug,name in [('training','hero-training.jpg'),('court','hero-court.jpg'),('movement','hero-running.jpg')]:
        source=MEDIA/name
        if source.exists():copy2(source,MEDIA/('collection-'+slug+'.jpg'))
    payload=dict(retrieved_on='2026-12-08',purpose='Local academic storefront prototype',
        price_policy='USD estimates supplied for demonstration; not live offers or sale-price claims',
        review_source='storefront/catalog.json.review_sources' if (STORE/'review_sources/Sports_and_Outdoors.json').exists() else 'examples/sports_catalogue_15x50.jsonl',
        review_policy='Original source texts and available source ratings; no invented authors, ratings, dates or verified-purchase badges',
        derived_assets=[dict(file='collection-'+slug+'.jpg',copied_from=name,
            sha256=sha256((MEDIA/('collection-'+slug+'.jpg')).read_bytes()).hexdigest())
            for slug,name in [('training','hero-training.jpg'),('court','hero-court.jpg'),('movement','hero-running.jpg')]
            if (MEDIA/('collection-'+slug+'.jpg')).exists()],assets=sources)
    (STORE/'ASSET_SOURCES.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return sources


def build():
    grouped=defaultdict(list)
    for line in (ROOT/'examples/sports_catalogue_15x50.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            row=json.loads(line);grouped[row['parent_asin']].append(row)
    collections=[]
    for slug,name,desc in [
        ('training','Training essentials','Build your own training ground. Equipment for strength, cardio and the everyday work.'),
        ('court','Court & field','For the first warm-up and the final whistle. Find your game-day essentials.'),
        ('racket','Racket sports','More rallies. More play. Gear for tennis, badminton and table tennis.'),
        ('movement','Everyday movement','Keep moving beyond the gym with footwear, activewear and outdoor essentials.')]:
        collections.append(dict(slug=slug,name=name,description=desc,image='/static/store/media/collection-'+slug+'.jpg'))
    products=[]
    for asin,slug,name,brand,collection,price,desc,details,url,page in PRODUCTS:
        rows=grouped[asin]
        if len(rows)!=50:raise ValueError('Expected50 original reviews: '+asin)
        image='/static/store/media/product-'+asin+'.jpg'
        images=[image]
        if any(p[0]==asin for p in SECONDARY):images.append('/static/store/media/product-'+asin+'-detail.jpg')
        products.append(dict(id=asin,slug=slug,name=name,brand=brand,collection=collection,
            price=price,price_is_estimate=True,compare_at=None,image=image,images=images,
            description=desc,details=details,badge='',review_count=len(rows),rating=None,
            source_title=rows[0]['product_title'],source_url=page,
            reviews=[dict(id=r['id'],text=r['review_text'],rating=None,title=None,author=None) for r in rows]))
    payload=dict(currency='USD',price_policy='Estimated demonstration prices; not live offers',
        collections=collections,products=products)
    STORE.mkdir(parents=True,exist_ok=True)
    (STORE/'catalog.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Keep the subsequent source-rating enrichment across catalogue rebuilds.
    rated_sources=STORE/'review_sources'
    if all((rated_sources/(category+'.json')).exists() for category in ('Sports_and_Outdoors','Clothing_Shoes_and_Jewelry')):
        from scripts.update_storefront_reviews import apply_sources
        payload=apply_sources()
        products=payload['products']
    print('CATALOG',len(products),'products',sum(p['review_count'] for p in products),'reviews',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');args=parser.parse_args()
    build();get_assets(args.download)
