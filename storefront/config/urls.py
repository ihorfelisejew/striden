from django.urls import include, path

urlpatterns = [path('', include('store.urls'))]
handler404 = 'store.views.not_found'
