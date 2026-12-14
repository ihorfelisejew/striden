import unittest
from storefront.store.aspect_aggregation import aggregate
from storefront.store.aspect_summary import score_votes


def record(index,name,sentiment='positive',dimension='comfort'):
    text=f'Review {index}: {name}.'
    return dict(id=str(index),status='done',mentions=[dict(property_name=name,
        dimension=dimension,target='current',sentiment=sentiment,evidence_quote=text,
        start=0,end=len(text))])


def product(records):
    return dict(id='test-product',reviews=[dict(id=r['id'],text=r['mentions'][0]['evidence_quote']) for r in records])


class DynamicCategoryTests(unittest.TestCase):
    def test_new_group_preserves_existing_votes_and_opposed_sentiments(self):
        records=[record(1,'grip comfort'),record(2,'odor','negative','odor_taste'),
                 record(3,'  GRIP   COMFORT  ','negative')]
        state=aggregate(product(records[:1]),records[:1])
        state=aggregate(product(records[:2]),records[1:2],base=state)
        self.assertEqual(len(state['all_topics']),2)
        state=aggregate(product(records),records[2:],base=state)
        self.assertEqual(len(state['all_topics']),2)
        grip=next(t for t in state['all_topics'] if t['name']=='grip comfort')
        self.assertEqual(grip['review_count'],2)
        self.assertEqual(grip['review_votes'],{'1':['positive'],'3':['negative']})
        self.assertEqual(score_votes(grip['review_votes']),3.0)

    def test_full_registry_survives_top_five_changes_and_matches_batch(self):
        records=[record(i,f'property {i}',dimension='new_property') for i in range(1,7)]
        state=None
        for i,r in enumerate(records):
            state=aggregate(product(records[:i+1]),[r],base=state)
        self.assertEqual(len(state['all_topics']),6)
        self.assertEqual(len(state['topics']),5)
        records.append(record(7,'property 6',dimension='new_property'))
        state=aggregate(product(records),records[-1:],base=state)
        self.assertEqual(state['topics'][0]['name'],'property 6')
        batch=aggregate(product(records),records)
        for k in ['all_topics','topics','review_votes','coverage','status']:
            self.assertEqual(state[k],batch[k])

    def test_distinct_names_are_not_a_semantic_equivalence_decision(self):
        records=[record(1,'dial adjustability',dimension='operation_usability'),
                 record(2,'dial operation',dimension='operation_usability')]
        self.assertEqual(len(aggregate(product(records),records)['all_topics']),2)


if __name__=='__main__':unittest.main()
