"""Sentiment-derived scores do not use customer stars or duplicate mentions."""
from django.test import SimpleTestCase
from .aspect_summary import score_votes,build_summary,complaint_text


class AspectScoreTests(SimpleTestCase):
    def test_scale_mixed_neutral_and_missing_feedback(self):
        self.assertEqual(score_votes({'r':['positive']}),5)
        self.assertEqual(score_votes({'r':['negative']}),1)
        self.assertEqual(score_votes({'r':['neutral']}),3)
        self.assertEqual(score_votes({'r':['positive','negative']}),3)
        self.assertEqual(score_votes({'r':['positive','positive'],'s':['negative']}),3)
        self.assertIsNone(score_votes({}))

    def test_aspect_analysis_does_not_produce_an_overall_product_score(self):
        topic=dict(name='grip',review_count=1,review_votes={'p':['positive']},
            sentiments=dict(positive=1,negative=0,neutral=0),evidence=[])
        result=build_summary(dict(topics=[topic]*8,review_votes={'p':['positive'],'n':['negative']},
            coverage=dict(total=2,analyzed=2,processed=2,failed=0),status='complete'))
        self.assertEqual(len(result['topics']),5)
        self.assertNotIn('overall_score',result)
        self.assertEqual(result['topics'][0]['score'],5)
        self.assertIn('No complaints',result['topics'][0]['complaint_text'])

    def test_complaint_has_source_negative_evidence_only(self):
        evidence=[dict(quote='feels good',sentiment='positive'),dict(quote='bad stitching',sentiment='negative')]
        topic=dict(name='stitch durability',review_count=1,review_votes={'r':['negative']},
            sentiments=dict(positive=0,negative=1,neutral=0),evidence=evidence)
        result=build_summary(dict(topics=[topic],review_votes={'r':['negative']},coverage={},status='partial'))
        self.assertEqual(result['topics'][0]['complaint_evidence'],[evidence[1]])
        self.assertEqual(result['topics'][0]['complaint_text'],'Users complain that the stitching is poor.')

    def test_puncture_is_summarized_without_copying_the_review(self):
        quote='She kicked it in a pile of wood chips and punctured the outer skin'
        text=complaint_text([dict(quote=quote)])
        self.assertEqual(text,'Users complain that wood chips can puncture the ball’s outer layer.')
        self.assertNotIn(quote,text)
        self.assertEqual(complaint_text([dict(quote='Not a “heavy duty” bench')]),
                         'Users complain that the bench is not suitable for heavy-duty workouts.')

    def test_unrecognized_evidence_is_not_copied_or_invented(self):
        quote='It took me about 25 minutes to assemble.'
        text=complaint_text([dict(quote=quote)])
        self.assertNotIn(quote,text)
        self.assertNotIn('Users complain:',text)
        self.assertIn('does not establish a specific complaint',text)

    def test_concrete_complaint_requires_evidence_of_the_problem(self):
        self.assertEqual(complaint_text([dict(quote='the dark color makes it harder  to see.')]),
                         'Users complain that the dark color makes the ball difficult to see.')
        text=complaint_text([dict(quote='Basketball and pump defective.')])
        self.assertIn('ball and pump are defective',text)
        self.assertNotIn('loses air',text)
        self.assertIn('bands roll up',complaint_text([dict(quote='These bands rolls up whenever you try to do an exercise')]))

    def test_mixed_review_is_not_counted_twice_in_display_breakdown(self):
        topic=dict(name='noise',review_count=3,review_votes={
            'a':['positive','negative'],'b':['positive'],'c':['neutral']},
            sentiments=dict(positive=2,negative=1,neutral=1),evidence=[])
        summary=build_summary(dict(topics=[topic],coverage={},status='complete'))
        self.assertEqual(summary['topics'][0]['tone_counts'],dict(positive=1,negative=0,neutral=1,mixed=1))
        self.assertTrue(summary['topics'][0]['limited_feedback'])

    def test_complaint_does_not_reverse_negation_and_can_show_two_issues(self):
        text=complaint_text([dict(quote='The ball does not lose air, but the box is damaged.')])
        self.assertNotIn('Users complain that the ball loses air',text)
        self.assertNotIn('poor value',complaint_text([dict(quote='Not a waste of money.')]))
        text=complaint_text([dict(quote='The phone number doesn’t work at all.'),
                             dict(quote='they said no repair service and replacement program')])
        self.assertIn('phone number does not work',text)
        self.assertIn('repair and replacement support is unavailable',text)
