import unittest
from copy import deepcopy
from storefront.store.semantic_grouping import SemanticRegistry, apply_semantic_groups
from storefront.store.aspect_aggregation import aggregate
from storefront.store.aspect_summary import score_votes
from tests.test_dynamic_categories import record, product


class SemanticGroupingTests(unittest.TestCase):
    def test_semantic_alias_and_opposite_sentiments_have_one_review_vote(self):
        vectors={'air retention':[1.,0.], 'holding air':[.99,.01], 'bounce':[0.,1.]}
        registry=SemanticRegistry(vectors,.95)
        first=registry.add('air retention',['liquid_containment'])
        second=registry.add('holding air',['liquid_containment'])
        self.assertEqual(second['action'],'semantic')
        self.assertEqual(first['group_id'],second['group_id'])
        registry.add('bounce',['sport_performance'])
        records=[record(1,'air retention','positive'),record(2,'holding air','negative')]
        records[0]['mentions'].append(dict(records[0]['mentions'][0],property_name='holding air',sentiment='negative'))
        original=aggregate(product(records),records);before=deepcopy(original)
        result=apply_semantic_groups(original,registry.state())
        self.assertEqual(original,before)
        self.assertEqual(len(result['all_topics']),1)
        topic=result['topics'][0]
        self.assertEqual(topic['review_count'],2)
        self.assertEqual(topic['review_votes'],{'1':['negative','positive'],'2':['negative']})
        self.assertEqual(score_votes(topic['review_votes']),2.)
        self.assertEqual(result['coverage'],original['coverage'])
        self.assertEqual(len(topic['evidence']),3)

    def test_dimension_conflict_and_complete_link_prevent_false_merges(self):
        vectors={'a':[1.,0.],'b':[.94,.342],'c':[.766,.643],'different':[1.,0.]}
        registry=SemanticRegistry(vectors,.9)
        a=registry.add('a',['comfort']);b=registry.add('b',['comfort'])
        self.assertEqual(a['group_id'],b['group_id'])
        self.assertNotEqual(registry.add('c',['comfort'])['group_id'],a['group_id'])
        self.assertNotEqual(registry.add('different',['durability'])['group_id'],a['group_id'])
        # Exact aliases remain stable if the extractor changes the coarse code.
        self.assertEqual(registry.add(' A ',['durability'])['group_id'],a['group_id'])

    def test_persistent_state_matches_batch_and_retains_preexisting_groups(self):
        vectors={'a':[1.,0.],'b':[.99,.01],'c':[0.,1.]}
        batch=SemanticRegistry(vectors,.95)
        for name in ['a','c','b']:batch.add(name)
        stream=None
        for name in ['a','c','b']:
            registry=SemanticRegistry(vectors,.95,state=stream)
            old={g['id'] for g in registry.groups};registry.add(name);stream=registry.state()
            self.assertLessEqual(old,{g['id']for g in registry.groups})
        self.assertEqual(stream,batch.state())

    def test_ambiguous_match_is_not_merged_and_missing_embedding_is_explicit(self):
        registry=SemanticRegistry({'a':[1.,0.],'b':[0.,1.],'c':[1.,1.]},.6,margin=.05)
        registry.add('a');registry.add('b')
        self.assertEqual(registry.add('c')['action'],'new')
        with self.assertRaises(ValueError):registry.add('not encoded')

    def test_high_similarity_cannot_merge_different_axes_components_or_functions(self):
        pairs=[('band width','band length','dimensions'),
               ('ball bounce','ball flight','sport_performance'),
               ('delivery timeliness','delivery condition','delivery'),
               ('durability','motor durability','durability'),
               ('exercise resistance levels','exercise resistance adjustment','exercise_performance')]
        for a,b,dimension in pairs:
            with self.subTest(a=a,b=b):
                registry=SemanticRegistry({a:[1.,0.],b:[1.,0.]},.6)
                self.assertNotEqual(registry.add(a,[dimension])['group_id'],registry.add(b,[dimension])['group_id'])


if __name__=='__main__':unittest.main()
