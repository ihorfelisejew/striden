from django.urls import path
from . import views

app_name = 'store'
urlpatterns = [
    path('', views.home, name='home'),
    path('collections/', views.collections, name='collections'),
    path('collections/<slug:slug>/', views.collection, name='collection'),
    path('products/<slug:slug>/', views.product, name='product'),
    path('products/<slug:slug>/analysis/',views.analysis_status,name='analysis_status'),
    path('products/<slug:slug>/reviews/<uuid:review_id>/retry/',views.retry_review_analysis,name='retry_review_analysis'),
    path('search/', views.search, name='search'),
    path('shop/', views.search, name='shop'),
    path('cart/', views.cart, name='cart'),
    path('cart/add/', views.cart_add, name='cart_add'),
    path('cart/update/', views.cart_update, name='cart_update'),
    path('cart/remove/', views.cart_remove, name='cart_remove'),
    path('checkout/', views.checkout, name='checkout'),
    path('order/<uuid:order_id>/', views.order, name='order'),
]
