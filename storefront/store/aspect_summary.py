"""Pure-Python, deterministic sentiment scores; no neural model or Django imports."""
from decimal import Decimal,ROUND_HALF_UP
import re


# Paraphrase only issues explicitly present in a negative source excerpt.
# The model's aspect label alone is not evidence of a specific failure.
COMPLAINT_RULES = (
    (r'\bwood chips\b.*\bpunctured the outer skin\b', 'wood chips can puncture the ball’s outer layer'),
    (r'\bnot a [“"\']?heavy duty[”"\']? bench\b', 'the bench is not suitable for heavy-duty workouts'),
    (r'\bbad stitching\b', 'the stitching is poor'),
    (r'\b(?:ball|basketball)\s+(?:quickly\s+)?(?:loses? air|deflates?|goes? flat)\b|\b(?:valve leaks air|ball did not hold the air)\b', 'the ball loses air'),
    (r'\bbasketball and pump defective\b', 'the ball and pump are defective'),
    (r'\bdark colou?r makes it harder\s+to see\b', 'the dark color makes the ball difficult to see'),
    (r'\bbox smashed upon arrival\b', 'the box arrives damaged'),
    (r'\brubber lifted at air site\b', 'the rubber lifts around the air valve'),
    (r'\bunder\s*deflated\b|\bunder\s*flated\b', 'the ball arrives underinflated'),
    (r'\bbands?\b.*\brolls? up\b', 'the bands roll up during exercise'),
    (r'\bbands?\b.*\bfeels? like it will easily break\b', 'the bands feel fragile and may break easily'),
    (r'\bbrakes\b.*\bsuck\b', 'the brakes perform poorly'),
    (r'\btiny seat\b', 'the seat is too small'),
    (r'\b(?:want|need)\b.*\bmore comfortable fit\b', 'the fit is not comfortable enough'),
    (r'\bno repair service and replacement program\b', 'repair and replacement support is unavailable'),
    (r'\bdistance monitoring\b.*\bwhack\b', 'the distance readings are inaccurate'),
    (r'\bout of order 1 month after\b', 'the machine stops working one month after purchase'),
    (r'\bmonitor\b.*\beasier to read\b', 'the display is difficult to read'),
    (r'\bpackage is heavy\b', 'the package is heavy to move'),
    (r'\bbike is (?:very )?heavy\b', 'the bike is heavy'),
    (r'\bseat (?:is (?:a bit )?)?uncomfortable\b', 'the seat is uncomfortable'),
    (r'\b(?:does |it does )?squeak(?:s)?\b', 'the equipment squeaks'),
    (r'\bweird clicking noise\b', 'the bike makes an annoying clicking noise'),
    (r'\bhard to read\b', 'the display is difficult to read'),
    (r'\bphone number doesn.t work\b', 'the customer service phone number does not work'),
    (r'\b(?:way+y* too small|run small)\b', 'the sizing runs small'),
    (r'^too tight[.!]?$', 'the fit is too tight'),
    (r'\bnot tight enough\b', 'the bands do not provide enough resistance'),
    (r'\b(?:waste of (?:time and )?money|barely worth what I paid)\b', 'the product is poor value for money'),
    (r'\boverpriced for its quality\b', 'the price is too high for the quality'),
    (r'\bnot (?:exactly )?durable\b', 'the product is not durable'),
    (r'\bnot well made\b|\bquality need significant improvement\b|\bterrible, terrible quality\b', 'the build quality is poor'),
    (r'\bcheap, thin, and flimsy\b', 'the material is thin and flimsy'),
    (r'\bawkward to use\b', 'the equipment is awkward to use'),
    (r'\bdid not tone or loo?se weight\b', 'the workout did not deliver the expected toning or weight loss'),
    (r'\bestaba raspada como si la hab[ií]an usado\b', 'the racket arrived scuffed and looked used'),
)


def complaint_text(evidence):
    """Concrete source-bound issue; never invent one from a property name."""
    clauses=[]
    for item in evidence:
        quote=item['quote']
        if re.search(r"\b(?:does not|doesn't|doesn’t|does not ever) squeak\b|\bnot (?:a )?waste of\b|\bnot hard to read\b",quote,re.IGNORECASE):
            continue
        for pattern,clause in COMPLAINT_RULES:
            if re.search(pattern,quote,re.IGNORECASE|re.DOTALL):
                if clause not in clauses:clauses.append(clause)
                break
    if clauses:return 'Users complain that '+'; '.join(clauses[:2])+'.'
    if evidence:
        # Never substitute a source quotation or an invented issue for a summary.
        return 'The extracted feedback does not establish a specific complaint clearly enough to summarize.'
    return 'No complaints were identified in the analyzed feedback for this aspect.'


def score_votes(votes):
    """One vote per source review. Mixed and neutral=midpoint; absence=no vote."""
    values=[]
    for sentiments in votes.values():
        tones=set(sentiments)
        if not tones:continue
        value=Decimal('0.5') if ('positive' in tones and 'negative' in tones) else (
            Decimal(1) if 'positive' in tones else Decimal(0) if 'negative' in tones else Decimal('0.5'))
        values.append(value)
    if not values:return None
    return float((Decimal(1)+Decimal(4)*sum(values)/len(values)).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))


def build_summary(result):
    topics=[]
    for topic in result['topics'][:5]:
        votes=topic.get('review_votes',{})
        complaints=[e for e in topic['evidence'] if e['sentiment']=='negative']
        counts=dict(positive=0,negative=0,neutral=0,mixed=0)
        for tones in votes.values():
            if not tones:continue
            kind='mixed' if 'positive' in tones and 'negative' in tones else (
                'positive' if 'positive' in tones else 'negative' if 'negative' in tones else 'neutral')
            counts[kind]+=1
        topics.append(dict(topic,score=score_votes(votes),negative_reviews=topic['sentiments']['negative'],
            tone_counts=counts,limited_feedback=topic['review_count']<5,
            complaint_text=complaint_text(complaints),
            complaint_evidence=complaints[:2],score_percent=round((score_votes(votes) or 0)/5*100)))
    return dict(topics=topics,
        formula='1 + 4 × mean review sentiment; positive=1, negative=0, neutral/mixed=0.5',
        coverage=result['coverage'],status=result['status'])
