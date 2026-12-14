"""Source-bound aggregation semantics: distinct reviews, targets and literal quotes."""
import unittest
from absa.site_export import aggregate


class ExportTests(unittest.TestCase):
    def test_new_review_can_promote_an_aspect_outside_previous_top_five(self):
        product=dict(id='p',reviews=[dict(id='old',text='good')])
        mentions=[dict(dimension='comfort',property_name='aspect '+str(i),sentiment='positive',target='current',
                       evidence_quote='good',start=0,end=4) for i in range(6)]
        base=aggregate(product,[dict(id='old',status='done',mentions=mentions)])
        self.assertNotIn('aspect 5',[t['name'] for t in base['topics']])
        updated=dict(id='p',reviews=product['reviews']+[dict(id='new',text='poor')])
        mention=dict(mentions[-1],sentiment='negative',evidence_quote='poor')
        merged=aggregate(updated,[dict(id='new',status='done',mentions=[mention])],base=base)
        self.assertEqual(merged['topics'][0]['name'],'aspect 5')
        self.assertEqual(merged['topics'][0]['review_count'],2)
        self.assertEqual(merged['coverage'],dict(total=2,processed=2,analyzed=2,failed=0))
        self.assertEqual(base['coverage']['total'],1)

    def test_same_property_with_inconsistent_dimensions_is_one_aspect(self):
        reviews=[dict(id='a',text='holds air'),dict(id='b',text='deflates')]
        records=[]
        for review,dimension,tone in zip(reviews,['liquid_containment','durability'],['positive','negative']):
            mention=dict(dimension=dimension,property_name='air retention',sentiment=tone,target='current',
                         evidence_quote=review['text'],start=0,end=len(review['text']))
            records.append(dict(id=review['id'],status='done',mentions=[mention]))
        result=aggregate(dict(id='p',reviews=reviews),records)
        self.assertEqual(len(result['topics']),1)
        topic=result['topics'][0]
        self.assertEqual(topic['review_count'],2)
        self.assertEqual(topic['sentiments'],dict(positive=1,negative=1,neutral=0))
        self.assertEqual(topic['dimensions'],['durability','liquid_containment'])

    def test_repeated_mentions_count_one_review_and_other_target_is_excluded(self):
        p=dict(id='p',reviews=[dict(id='r',text='good grip')])
        m=dict(dimension='comfort',property_name='grip comfort',sentiment='positive',target='current',
               evidence_quote='good grip',start=0,end=9)
        records=[dict(id='r',status='done',mentions=[m,dict(m),dict(m,target='other',property_name='other grip')])]
        result=aggregate(p,records)
        self.assertEqual(result['coverage'],dict(total=1,processed=1,analyzed=1,failed=0))
        self.assertEqual(len(result['topics']),1)
        self.assertEqual(result['topics'][0]['sentiments']['positive'],1)
        self.assertEqual(len(result['topics'][0]['evidence']),1)

    def test_failures_remain_in_coverage_without_invented_sentiment(self):
        p=dict(id='p',reviews=[dict(id='r',text='unknown'),dict(id='r2',text='unknown')])
        result=aggregate(p,[dict(id='r',status='failed',mentions=[])])
        self.assertEqual(result['status'],'partial')
        self.assertEqual(result['coverage'],dict(total=2,processed=1,analyzed=0,failed=1))
        self.assertEqual(result['topics'],[])

    def test_top_five_keeps_overall_votes_from_every_aspect(self):
        p=dict(id='p',reviews=[dict(id='r',text='good')])
        mentions=[dict(dimension='comfort',property_name='aspect '+str(i),sentiment='positive',target='current',
            evidence_quote='good',start=0,end=4) for i in range(8)]
        result=aggregate(p,[dict(id='r',status='done',mentions=mentions)])
        self.assertEqual(len(result['topics']),5)
        self.assertEqual(result['review_votes'],{'r':['positive']})
        self.assertTrue(all(t['review_votes']=={'r':['positive']} for t in result['topics']))

    def test_negative_evidence_survives_many_earlier_positive_quotes(self):
        reviews=[dict(id='p'+str(i),text='nice') for i in range(4)]+[dict(id='bad',text='broken')]
        p=dict(id='p',reviews=reviews);records=[]
        for r in reviews:
            negative=r['id']=='bad'
            m=dict(dimension='durability',property_name='seam durability',sentiment='negative' if negative else 'positive',
                target='current',evidence_quote=r['text'],start=0,end=len(r['text']))
            records.append(dict(id=r['id'],status='done',mentions=[m]))
        result=aggregate(p,records);topic=result['topics'][0]
        self.assertEqual(topic['evidence'][0]['quote'],'broken')
        self.assertEqual(topic['sentiments'],dict(positive=4,negative=1,neutral=0))
