from decimal import Decimal
import re
from django.contrib import messages
from django.core.paginator import Paginator
from django.db import transaction
from django.utils import timezone
from django.template.loader import render_to_string
from django.http import Http404, JsonResponse
from django.shortcuts import redirect, render, get_object_or_404
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_GET, require_POST, require_http_methods
from .catalog import load_catalog, find_product, update_review_stats
from .cart import summary, MAX_QUANTITY
from .forms import CheckoutForm, ReviewForm
from .models import Order, Review
from .insights import product_insights
from .aspect_aggregation import fingerprint
from .review_analysis import start_review_worker


def _filtered(products, q, sort):
    if q:
        products = [p for p in products if q.casefold() in ' '.join(str(p.get(k,'')) for k in ('name','brand','description','collection_name')).casefold()]
    sorts = {'price_asc':(lambda p:p['price'],False), 'price_desc':(lambda p:p['price'],True),
             'price-asc':(lambda p:p['price'],False), 'price-low':(lambda p:p['price'],False),
             'price-desc':(lambda p:p['price'],True), 'price-high':(lambda p:p['price'],True),
             'name':(lambda p:p['name'].casefold(),False), 'popular':(lambda p:p['review_count'],True),
             'reviews':(lambda p:p['review_count'],True), 'rating':(lambda p:p.get('rating') or 0,True)}
    if sort in sorts:
        key,reverse_sort = sorts[sort]
        products = sorted(products,key=key,reverse=reverse_sort)
    return products


@require_GET
def home(request):
    catalog = load_catalog()
    products = catalog['products']
    return render(request,'store/home.html',dict(products=products,
        featured_products=products[:8], popular_product=products[0] if products else None, active_nav='home'))


@require_GET
def collections(request):
    return render(request,'store/collections.html',dict(active_nav='collections', products=load_catalog()['products']))


@require_GET
def collection(request,slug):
    catalog = load_catalog()
    selected = next((c for c in catalog['collections'] if c['slug']==slug),None)
    if selected is None:raise Http404('Collection not found')
    q = request.GET.get('q','').strip()[:160];sort = request.GET.get('sort','featured')
    products = _filtered([p for p in catalog['products'] if p.get('collection')==slug],q,sort)
    return render(request,'store/collection.html',dict(collection=selected,products=products,
        q=q,sort=sort,result_count=len(products),active_nav='collections'))


@require_GET
def search(request):
    q=request.GET.get('q','').strip()[:160];sort=request.GET.get('sort','featured')
    products=_filtered(load_catalog()['products'],q,sort)
    return render(request,'store/collection.html',dict(collection=dict(name='All gear',slug='',
        description='Search the collection. Find the gear that fits your sport.'),products=products,
        q=q,sort=sort,result_count=len(products),is_search=True,active_nav='collections'))


def _review_context(selected):
    stored=list(Review.objects.filter(product_id=selected['id']))
    local_reviews=[dict(id='site-'+str(r.id),author_name=r.author_name,rating=r.rating,text=r.text,
                        created_at=r.created_at,source='website',analysis_status=r.analysis_status,
                        analysis_label=r.get_analysis_status_display(),analysis_result=r.analysis_result,review_pk=str(r.pk))
                   for r in stored]
    selected['reviews']=local_reviews+selected['reviews']
    update_review_stats(selected)
    pending=sum(r.analysis_status in ('queued','processing') for r in stored)
    if pending:transaction.on_commit(start_review_worker)
    return dict(product=selected,absa_insights=product_insights(selected),pending_review_count=pending,
        failed_review_count=sum(r.analysis_status=='failed' for r in stored),
        analysis_revision=fingerprint([(str(r.pk),r.analysis_status,r.analysis_updated_at.isoformat()) for r in stored]),
        review_statuses=[dict(id=str(r.pk),status=r.analysis_status,label=r.get_analysis_status_display()) for r in stored])


@require_http_methods(['GET','POST'])
def product(request,slug):
    selected=find_product(slug)
    if selected is None:raise Http404('Product not found')
    form=ReviewForm(request.POST if request.method=='POST' else None)
    if request.method=='POST' and form.is_valid():
        review=Review.objects.create(product_id=selected['id'],**form.cleaned_data)
        transaction.on_commit(start_review_worker)
        messages.success(request,'Thank you! Your review is published and queued for analysis.')
        return redirect(reverse('store:product',args=[slug])+'#review-site-'+str(review.id))
    context=_review_context(selected)
    reviews=selected['reviews']
    review_q=request.GET.get('review_q','').strip()[:160]
    if review_q:reviews=[r for r in reviews if review_q.casefold() in r.get('text','').casefold()]
    rating=request.GET.get('rating','')
    if rating in ('1','2','3','4','5'):
        reviews=[r for r in reviews if r.get('rating') is not None and str(r['rating']).split('.')[0]==rating]
    page=Paginator(reviews,10).get_page(request.GET.get('page'))
    candidates=[p for p in load_catalog()['products'] if p['id']!=selected['id']]
    candidates.sort(key=lambda p:p.get('collection')!=selected.get('collection'))
    context.update(dict(recommendations=candidates[:4],
        reviews=page,review_page=page,review_count=selected['review_count'],rating_filter=rating,review_q=review_q,
        review_form=form,active_nav='collections'))
    return render(request,'store/product.html',context,status=400 if request.method=='POST' else 200)


@require_GET
def analysis_status(request,slug):
    selected=find_product(slug)
    if selected is None:raise Http404('Product not found')
    context=_review_context(selected)
    response=JsonResponse(dict(html=render_to_string('store/_insights.html',context,request=request),
        revision=context['analysis_revision'],pending=context['pending_review_count'],reviews=context['review_statuses']))
    response['Cache-Control']='no-store'
    return response


@require_POST
def retry_review_analysis(request,slug,review_id):
    selected=find_product(slug)
    if selected is None:raise Http404('Product not found')
    review=get_object_or_404(Review,pk=review_id,product_id=selected['id'])
    if review.analysis_status=='failed':
        Review.objects.filter(pk=review.pk,analysis_status='failed').update(analysis_status='queued',analysis_error='',analysis_updated_at=timezone.now())
        transaction.on_commit(start_review_worker)
    return redirect(reverse('store:product',args=[slug])+'#review-site-'+str(review.pk))


@require_GET
def cart(request):
    return render(request,'store/cart.html',dict(active_nav='cart'))


def _next(request,default='cart'):
    value=request.POST.get('next','')
    if value.startswith('/') and url_has_allowed_host_and_scheme(value,allowed_hosts={request.get_host()},require_https=request.is_secure()):
        return value
    return reverse('store:'+default)


def _reply(request,ok,message,status=200):
    if request.headers.get('X-Requested-With')=='XMLHttpRequest':
        current=summary(request)
        value=dict(ok=ok,cart_count=current['cart_count'],cart_total=str(current['cart_total']))
        value['message' if ok else 'error']=message
        return JsonResponse(value,status=status)
    (messages.success if ok else messages.error)(request,message)
    return redirect(_next(request))


def _quantity(value,allow_zero=False):
    text=str(value).strip()
    if not re.fullmatch(r'\d{1,4}',text):raise ValueError('Choose a whole-number quantity from1 to20.')
    n=int(text)
    if n==0 and not allow_zero:raise ValueError('Choose at least one item.')
    return min(n,MAX_QUANTITY)


def _cart_action(request,action):
    selected=find_product(request.POST.get('product_id') or request.POST.get('product_slug') or request.POST.get('slug'))
    if selected is None:return _reply(request,False,'This product is not available.',400)
    source=request.session.get('cart',{});items=source.copy() if isinstance(source,dict) else {}
    key=selected['id']
    try:
        if action=='remove':items.pop(key,None)
        else:
            quantity=_quantity(request.POST.get('quantity','1'),allow_zero=action=='update')
            previous=items.get(key,0)
            if type(previous) is not int or not 0<=previous<=MAX_QUANTITY:previous=0
            quantity=min(MAX_QUANTITY,quantity+previous) if action=='add' else quantity
            if quantity:items[key]=quantity
            else:items.pop(key,None)
    except ValueError as error:return _reply(request,False,str(error),400)
    request.session['cart']=items
    message='Added to your bag.' if action=='add' else 'Your bag has been updated.'
    return _reply(request,True,message)


@require_POST
def cart_add(request):return _cart_action(request,'add')


@require_POST
def cart_update(request):return _cart_action(request,'update')


@require_POST
def cart_remove(request):return _cart_action(request,'remove')


@require_http_methods(['GET','POST'])
def checkout(request):
    current=summary(request)
    if not current['cart_items']:
        messages.info(request,'Add something to your bag before checkout.')
        return redirect('store:cart')
    form=CheckoutForm(request.POST if request.method=='POST' else None)
    if request.method=='POST' and form.is_valid():
        snapshot=[dict(product_id=i['product']['id'],slug=i['product']['slug'],name=i['product']['name'],
            image=i['product']['image'],price=str(i['product']['price']),quantity=i['quantity'],line_total=str(i['line_total']))
            for i in current['cart_items']]
        created=Order.objects.create(**form.cleaned_data,items=snapshot,subtotal=current['cart_total'],
            shipping=current['shipping'],total=current['order_total'])
        ids=request.session.get('orders',[])
        request.session['orders']=(ids+[str(created.id)])[-30:]
        request.session['cart']={}
        return redirect('store:order',order_id=created.id)
    return render(request,'store/checkout.html',dict(form=form,active_nav='cart',is_demo_checkout=True))


@require_GET
def order(request,order_id):
    if str(order_id) not in request.session.get('orders',[]):raise Http404('Order not found')
    selected=get_object_or_404(Order,id=order_id)
    return render(request,'store/order.html',dict(order=selected,items=selected.items,is_demo_checkout=True))


def not_found(request,exception):
    return render(request,'store/404.html',status=404)
