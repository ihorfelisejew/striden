"""Versioned open-property contract shared by training and production."""
from dataclasses import dataclass,field,asdict
import hashlib
import json
import re

CONTRACT='open-property-v1'


@dataclass(frozen=True)
class Review:
    id:str
    product_id:str
    text:str
    product_title:str
    product_type:str=''
    def __post_init__(self):
        if not all(isinstance(v,str) and v.strip() for v in (self.id,self.product_id,self.text,self.product_title)):
            raise ValueError('Review identity, text and registered product title are required')


@dataclass(frozen=True)
class Property:
    name:str
    description:str
    def __post_init__(self):
        if not isinstance(self.name,str) or not 1<=len(self.name.split())<=8 or len(self.name)>100:
            raise ValueError('A generated short property name is required; no opinion-copy fallback')
        if not isinstance(self.description,str) or not 2<=len(self.description.split())<=60:
            raise ValueError('A property sense description is required')


@dataclass(frozen=True)
class Mention:
    property:Property
    quote:str
    occurrence:int
    start:int
    end:int
    target:str
    sentiment:str|None=None
    category_id:str|None=None
    resolution:dict=field(default_factory=dict)


@dataclass
class Outcome:
    review:Review
    mentions:list[Mention]
    rejected:list[dict]
    raw_outputs:list[str]
    status:str
    error:str|None=None
    def json(self):return asdict(self)


@dataclass(frozen=True)
class ExtractionWindow:
    raw:str
    context_start:int
    context_end:int
    owned_start:int
    owned_end:int


def anchors(text,quote):
    if not isinstance(quote,str) or not quote:raise ValueError('Nonempty literal evidence required')
    return [(m.start(),m.end()) for m in re.finditer(re.escape(quote),text)]


def parse_mentions(raw,review):
    """Validate per mention; preserve good mentions and expose every rejected one."""
    data=json.loads(raw)
    if not isinstance(data,dict) or set(data)!={'mentions'} or not isinstance(data['mentions'],list):
        raise ValueError('Expected the versioned {mentions:[...]} output, not legacy triples')
    accepted=[];rejected=[];seen=set()
    for index,item in enumerate(data['mentions']):
        try:
            if not isinstance(item,dict):raise ValueError('Mention must be an object')
            if set(item)!={'property_name','property_description','evidence_quote','occurrence','target'}:
                raise ValueError('Missing/unknown mention fields')
            prop=Property(item['property_name'].strip(),item['property_description'].strip())
            if item['target'] not in {'current','other','unclear'}:raise ValueError('Invalid product referent')
            occurrence=item['occurrence']
            if type(occurrence) is not int or occurrence<0:raise ValueError('Occurrence must be a nonnegative integer')
            positions=anchors(review.text,item['evidence_quote'])
            if occurrence>=len(positions):raise ValueError('Evidence occurrence not present in original review')
            start,end=positions[occurrence]
            key=(prop.name.casefold(),prop.description.casefold(),start,end,item['target'])
            if key in seen:continue
            seen.add(key)
            accepted.append(Mention(prop,item['evidence_quote'],occurrence,start,end,item['target']))
        except (ValueError,TypeError,AttributeError) as error:
            rejected.append({'index':index,'proposal':item,'reason':str(error)})
    return accepted,rejected


def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def bundle_identity(bundle):
    return fingerprint({k:bundle[k] for k in ('contract','model_files','runtime_code','equivalence_threshold','equivalence_margin')})
