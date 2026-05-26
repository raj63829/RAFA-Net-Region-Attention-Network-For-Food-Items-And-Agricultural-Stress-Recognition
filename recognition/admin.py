from django.contrib import admin
from .models import PredictionResult, TrainedModel

@admin.register(PredictionResult)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['id', 'category_type', 'predicted_label', 'confidence', 'model_used', 'created_at']
    list_filter = ['category_type', 'model_used']
    ordering = ['-created_at']

@admin.register(TrainedModel)
class TrainedModelAdmin(admin.ModelAdmin):
    list_display = ['name', 'category', 'accuracy', 'precision', 'recall', 'f1_score', 'created_at']
    list_filter = ['category']
    ordering = ['-accuracy']
