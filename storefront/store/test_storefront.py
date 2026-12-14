"""Checks against the shipped catalogue and actual rendered storefront templates."""
from pathlib import Path
import json
from django.test import TestCase
from django.conf import settings
from .catalog import load_catalog


class ShippedStorefrontTests(TestCase):
    def test_home_and_each_shipped_collection_and_product_render(self):
        catalog=load_catalog()
        home=self.client.get('/')
        self.assertEqual(home.status_code,200)
        self.assertContains(home,'hero-product-tile',count=3)
        for collection in catalog['collections']:
            self.assertEqual(self.client.get('/collections/'+collection['slug']+'/').status_code,200)
        for product in catalog['products']:
            response=self.client.get('/products/'+product['slug']+'/')
            self.assertEqual(response.status_code,200)
            self.assertContains(response,product['name'])
        self.assertEqual(self.client.get('/collections/').status_code,200)
        self.assertEqual(self.client.get('/cart/').status_code,200)

    def test_sort_values_from_real_select_sort_both_directions(self):
        for sort,reverse in [('price_asc',False),('price_desc',True)]:
            response=self.client.get('/shop/',{'sort':sort})
            values=[p['price'] for p in response.context['products']]
            self.assertEqual(values,sorted(values,reverse=reverse))

    def test_shipped_reviews_are_original_and_all_product_media_exist(self):
        root=settings.BASE_DIR
        original={}
        for source in (root/'review_sources').glob('*.json'):
            data=json.loads(source.read_text(encoding='utf-8'))
            if not isinstance(data.get('products'),dict):continue
            for asin,reviews in data['products'].items():
                original.update({(asin,str(r['id'])):(r['text'],r['rating']) for r in reviews})
        catalog=load_catalog();counts=[]
        for product in catalog['products']:
            self.assertGreater(len(product['reviews']),0)
            counts.append(len(product['reviews']))
            for review in product['reviews']:
                self.assertEqual((review['text'],review['rating']),original[product['id'],str(review['id'])])
                self.assertIn(review['rating'],(1,2,3,4,5))
            for path in [product['image'],*product['images']]:
                self.assertTrue(path.startswith('/static/'))
                asset=root/path.lstrip('/')
                self.assertTrue(asset.is_file(),str(asset))
                self.assertGreater(asset.stat().st_size,100)
        self.assertGreater(len(set(counts)),1)

    def test_cards_hide_review_counts_and_reviews_show_only_text_and_source_stars(self):
        self.assertNotContains(self.client.get('/shop/'),'real reviews')
        product=load_catalog()['products'][0]
        response=self.client.get('/products/'+product['slug']+'/')
        self.assertContains(response,'review-stars')
        self.assertNotContains(response,'Customer review')
        self.assertNotContains(response,'Original review text')
        self.assertNotContains(response,'review-avatar')

    def test_real_checkout_templates_complete_without_charging(self):
        product=load_catalog()['products'][0]
        response=self.client.post('/cart/add/',{'product_id':product['id'],'quantity':'2'})
        self.assertEqual(response.status_code,302)
        self.assertContains(self.client.get('/cart/'),product['name'])
        self.assertContains(self.client.get('/checkout/'),'Place demo order')
        response=self.client.post('/checkout/',dict(full_name='Demo Test',email='demo@example.com',
            address='Example Road',city='Example City',postal_code='10001',country='United States'))
        self.assertEqual(response.status_code,302)
        self.assertContains(self.client.get(response.url),'You have not been charged.')
        self.assertContains(self.client.get('/cart/'),'Your bag’s empty.')
