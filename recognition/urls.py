from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict_page, name='predict'),
    path('predict/run/', views.predict, name='predict_run'),
    path('train/', views.train_view, name='train'),
    path('compare/', views.compare_view, name='compare'),
    path('dashboard/', views.dashboard, name='dashboard'),
]
