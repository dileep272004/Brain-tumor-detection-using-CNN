from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_mri, name='upload'),
    path('result/<int:pk>/', views.result, name='result'),
    path('pdf/<int:pk>/', views.generate_pdf, name='generate_pdf'),
    path('history/', views.prediction_history, name='history'),
    # Other pages
    path('tumor-types/', views.tumor_types, name='tumor_types'),
    path('symptoms/', views.symptoms, name='symptoms'),
    path('treatment/', views.treatment, name='treatment'),
    path('precautions/', views.precautions, name='precautions'),
    path('insights/', views.insights, name='insights'),
]