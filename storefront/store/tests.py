"""Functional storefront tests using isolated catalogue/database and real sessions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from decimal import Decimal
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from .models import Order


class StorefrontTests(TestCase):
    def test_customer_rating_uses_half_up_rounding_and_excludes_missing_stars(self):
        from .catalog import load_catalog
        catalog=json.loads(self.path.read_text(encoding='utf-8'))
        catalog['products'][0]['reviews']=[dict(id=str(i),text='Review',rating=r)
            for i,r in enumerate([4,4,4,5,None])]
        self.path.write_text(json.dumps(catalog),encoding='utf-8')
        product=load_catalog()['products'][0]
        self.assertEqual(product['rating_count'],4)
        self.assertEqual(product['rating'],4.3)

    def setUp(self):
        self.directory=TemporaryDirectory()
        self.path=Path(self.directory.name)/'catalog.json'
        reviews=[dict(id=str(i),text='Unique comfort needle' if i==5 else f'Original source review {i}',rating=None) for i in range(23)]
        def product(pid,slug,name,price,collection):
            return dict(id=pid,slug=slug,name=name,brand='Source brand',collection=collection,price=price,
                compare_at=None,image='/static/store/media/gear.jpg',images=[],description='Sport equipment',
                details=[],badge='',review_count=999,reviews=reviews,rating=None)
        self.path.write_text(json.dumps(dict(collections=[dict(slug='training',name='Training',description='Move'),
            dict(slug='court',name='Court',description='Play')],products=[
                product('P1','training-ball','Training ball','19.99','training'),
                product('P2','bench','Weight bench','80.00','training'),
                product('P3','racket','Court racket','39.99','court')])),encoding='utf-8')
        templates={f'store/{name}.html':'{% csrf_token %}{{ product.name }}{{ form.as_p }}{{ order.id }}'
                   for name in ('home','collections','collection','product','cart','checkout','order','404')}
        self.settings_override=override_settings(CATALOG_PATH=self.path,TEMPLATES=[{
            'BACKEND':'django.template.backends.django.DjangoTemplates','APP_DIRS':False,
            'OPTIONS':{'loaders':[('django.template.loaders.locmem.Loader',templates)],
                'context_processors':['django.template.context_processors.request',
                                      'django.contrib.messages.context_processors.messages',
                                      'store.context_processors.storefront']}}])
        self.settings_override.enable()
        self.addCleanup(self.settings_override.disable)
        self.addCleanup(self.directory.cleanup)

    def add(self,quantity='1',**extra):
        return self.client.post(reverse('store:cart_add'),dict(product_id='P1',quantity=quantity,**extra),
                                HTTP_X_REQUESTED_WITH='XMLHttpRequest')

    def test_all_requested_pages_and_unknown_routes(self):
        for path in ['/','/collections/','/collections/training/','/shop/','/search/?q=ball','/products/training-ball/','/cart/']:
            with self.subTest(path=path):self.assertEqual(self.client.get(path).status_code,200)
        self.assertEqual(self.client.get('/products/missing/').status_code,404)
        self.assertEqual(self.client.get('/collections/missing/').status_code,404)

    def test_cart_prices_are_server_side_decimal_and_free_shipping_threshold(self):
        self.assertTrue(self.add('3',price='0.01').json()['ok'])
        response=self.client.get('/cart/')
        self.assertEqual(response.context['cart_total'],Decimal('59.97'))
        self.assertEqual(response.context['shipping'],Decimal('8.00'))
        self.assertEqual(response.context['order_total'],Decimal('67.97'))
        self.add('3')
        response=self.client.get('/cart/')
        self.assertEqual(response.context['cart_total'],Decimal('119.94'))
        self.assertEqual(response.context['shipping'],Decimal('0.00'))

    def test_invalid_quantities_do_not_mutate_and_large_valid_values_clamp(self):
        self.add('2')
        for value in ('-1','1.5','','NaN','999999','0'):
            with self.subTest(value=value):
                self.assertEqual(self.add(value).status_code,400)
                self.assertEqual(self.client.session['cart']['P1'],2)
        self.assertEqual(self.add('9999').json()['cart_count'],20)
        self.assertEqual(self.add('1').json()['cart_count'],20)

    def test_update_remove_and_empty_cart(self):
        self.add('3')
        self.client.post(reverse('store:cart_update'),dict(product_id='P1',quantity='2'))
        self.assertEqual(self.client.session['cart']['P1'],2)
        self.client.post(reverse('store:cart_update'),dict(product_id='P1',quantity='0'))
        self.assertEqual(self.client.session['cart'],{})
        self.assertEqual(self.client.get('/cart/').context['order_total'],Decimal('0.00'))
        self.add()
        self.client.post(reverse('store:cart_remove'),dict(product_id='P1'))
        self.assertEqual(self.client.session['cart'],{})

    def test_csrf_required_and_mutations_are_post_only(self):
        client=Client(enforce_csrf_checks=True)
        url=reverse('store:cart_add')
        self.assertEqual(client.get(url).status_code,405)
        self.assertEqual(client.post(url,dict(product_id='P1')).status_code,403)
        client.get('/cart/')
        token=client.cookies['csrftoken'].value
        self.assertEqual(client.post(url,dict(product_id='P1',csrfmiddlewaretoken=token)).status_code,302)

    def test_unknown_products_and_redirect_destination_are_safe(self):
        response=self.client.post(reverse('store:cart_add'),dict(product_id='UNKNOWN'),HTTP_X_REQUESTED_WITH='XMLHttpRequest')
        self.assertEqual(response.status_code,400)
        self.assertFalse(response.json()['ok'])
        response=self.client.post(reverse('store:cart_add'),dict(product_id='P1',next='https://evil.example'))
        self.assertEqual(response.url,reverse('store:cart'))

    def test_search_sort_and_review_pagination_use_real_source_values(self):
        response=self.client.get('/shop/',dict(q='ball',sort='price-desc'))
        self.assertEqual([p['id'] for p in response.context['products']],['P1'])
        response=self.client.get('/collections/training/',dict(sort='price-desc'))
        self.assertEqual([p['id'] for p in response.context['products']],['P2','P1'])
        response=self.client.get('/products/training-ball/',dict(page=3))
        self.assertEqual(len(response.context['reviews']),3)
        self.assertEqual(response.context['product']['review_count'],23)
        self.assertIsNone(response.context['product']['rating'])
        response=self.client.get('/products/training-ball/',dict(review_q='needle'))
        self.assertEqual(len(response.context['reviews']),1)

    def test_checkout_creates_demo_order_clears_cart_and_is_session_private(self):
        self.add('2')
        fields=dict(full_name='Casey Runner',email='casey@example.com',address='10 Court Lane',
                    city='Portland',postal_code='97201',country='United States',total='0.01')
        response=self.client.post('/checkout/',fields)
        self.assertEqual(response.status_code,302)
        created=Order.objects.get()
        self.assertEqual(created.total,Decimal('47.98'))
        self.assertEqual(created.status,'demo_confirmed')
        self.assertEqual(self.client.session['cart'],{})
        self.assertEqual(self.client.get(response.url).status_code,200)
        self.assertEqual(Client().get(response.url).status_code,404)
        self.client.post('/checkout/',fields)
        self.assertEqual(Order.objects.count(),1)

    def test_checkout_invalid_form_retains_cart_and_has_no_order(self):
        self.add()
        response=self.client.post('/checkout/',dict(full_name='Person',email='invalid'))
        self.assertEqual(response.status_code,200)
        self.assertTrue(response.context['form'].errors)
        self.assertEqual(Order.objects.count(),0)
        self.assertEqual(self.client.session['cart']['P1'],1)

    def test_tampered_session_cart_cannot_create_negative_or_unknown_lines(self):
        session=self.client.session
        session['cart']={'P1':-4,'P2':'3','UNKNOWN':10}
        session.save()
        response=self.client.get('/cart/')
        self.assertEqual(response.context['cart_count'],0)
        self.assertEqual(response.context['cart_total'],Decimal('0.00'))
