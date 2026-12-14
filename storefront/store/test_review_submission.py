"""Review persistence, validation, source pagination and honest AI coverage."""
from decimal import Decimal, ROUND_HALF_UP
from urllib.parse import urlsplit, parse_qs, unquote
from django.test import TestCase, Client
from django.urls import reverse
from .catalog import load_catalog
from .models import Review


class ReviewSubmissionTests(TestCase):
    def setUp(self):
        self.product=load_catalog()['products'][0]
        self.url=reverse('store:product',args=[self.product['slug']])

    def test_submission_is_saved_displayed_and_changes_customer_average(self):
        response=self.client.post(self.url,dict(author_name='Alex',rating='5',text='Comfortable to use and well made.'))
        self.assertEqual(response.status_code,302)
        review=Review.objects.get()
        self.assertEqual(review.product_id,self.product['id'])
        self.assertEqual(review.rating,5)
        response=self.client.get(response.url)
        self.assertContains(response,'Comfortable to use and well made.')
        self.assertContains(response,'Alex')
        self.assertContains(response,'1 review awaiting analysis.')
        product=response.context['product']
        self.assertEqual(product['review_count'],self.product['review_count']+1)
        stars=[Decimal(str(r['rating'])) for r in self.product['reviews']]+[Decimal(5)]
        expected=float((sum(stars)/len(stars)).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))
        self.assertEqual(product['rating'],expected)
        self.assertEqual(product['reviews'][0]['id'],'site-'+str(review.id))
        self.client.get(response.request['PATH_INFO'])
        self.assertEqual(Review.objects.count(),1)

    def test_invalid_input_is_not_saved_and_form_remains_open(self):
        for rating in ['0','6','2.5','']:
            response=self.client.post(self.url,dict(author_name='Alex',rating=rating,text='Some useful feedback about the product.'))
            self.assertEqual(response.status_code,400)
            self.assertContains(response,'class="review-composer" open',status_code=400)
        response=self.client.post(self.url,dict(author_name=' ',rating='5',text=' '))
        self.assertEqual(response.status_code,400)
        self.assertEqual(Review.objects.count(),0)

    def test_unknown_product_and_missing_csrf_are_rejected(self):
        self.assertEqual(self.client.post('/products/no-such-product/',{}).status_code,404)
        self.assertEqual(Client(enforce_csrf_checks=True).post(self.url,{}).status_code,403)
        self.assertEqual(Review.objects.count(),0)

    def test_review_content_is_escaped_and_searchable(self):
        self.client.post(self.url,dict(author_name='<b>Alex</b>',rating='4',text='<script>alert(1)</script> A searchable local opinion.'))
        response=self.client.get(self.url,dict(review_q='searchable local'))
        self.assertContains(response,'&lt;script&gt;alert(1)&lt;/script&gt;')
        self.assertContains(response,'&lt;b&gt;Alex&lt;/b&gt;')
        self.assertNotContains(response,'<script>alert(1)</script>')
        self.assertEqual(response.context['reviews'].paginator.count,1)

    def test_source_links_still_find_original_reviews_after_new_reviews(self):
        Review.objects.bulk_create([Review(product_id=self.product['id'],author_name='Alex',rating=4,
                                          text='A locally submitted review.') for _ in range(11)])
        response=self.client.get(self.url)
        result=response.context['absa_insights']
        self.assertIsNotNone(result)
        evidence=result['summary']['topics'][0]['evidence'][0]
        target=evidence['source_url']
        self.assertEqual(parse_qs(urlsplit(target).query)['page'],['2'])
        source=self.client.get(self.url+target)
        anchor=unquote(urlsplit(target).fragment)
        self.assertContains(source,'id="'+anchor+'"')
        self.assertEqual(result['coverage']['total'],self.product['review_count']+11)
