import os
import json
from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse
from django.contrib import messages
from django.conf import settings
from .models import PredictionResult, TrainedModel
from .ml_utils import (
    train_single_model, train_all_models, predict_image,
    generate_confusion_matrix_chart, generate_metrics_bar_chart,
    generate_model_comparison_chart, generate_multi_metric_comparison,
    generate_training_curve, generate_class_distribution_pie,
    generate_radar_chart, generate_confidence_bar,
    CATEGORY_CONFIG, MODEL_REGISTRY
)

def home(request):
    recent = PredictionResult.objects.all()[:8]
    total_preds = PredictionResult.objects.count()
    trained_models = TrainedModel.objects.all()
    arch_steps = [
        'Input Image (any size)',
        'Resize to 224×224 pixels',
        'ResNet50 Backbone — Feature Extraction',
        'Region Attention Block — Focus on Key Areas',
        'Spatial Pyramid Pooling (SPP)',
        'Fully Connected Layer (512→256)',
        'Softmax Classifier → Predicted Class',
    ]
    return render(request, 'recognition/home.html', {
        'recent_predictions': recent,
        'total_predictions': total_preds,
        'trained_models': trained_models,
        'categories': list(CATEGORY_CONFIG.keys()),
        'arch_steps': arch_steps,
    })

def predict(request):
    if request.method == 'POST':
        category = request.POST.get('category', 'food')
        image_file = request.FILES.get('image')

        if not image_file:
            messages.error(request, 'Please upload an image.')
            return redirect('home')

        # Save the image
        pred_obj = PredictionResult(category_type=category, image_name=image_file.name)
        pred_obj.image = image_file
        pred_obj.predicted_label = 'Processing...'
        pred_obj.confidence = 0
        pred_obj.save()

        # Run prediction
        image_path = pred_obj.image.path if pred_obj.image else image_file.name
        result = predict_image(image_path, category)

        pred_obj.predicted_label = result['predicted_label']
        pred_obj.confidence = result['confidence']
        pred_obj.model_used = result['model_used']
        pred_obj.save()

        # Generate confidence chart
        conf_chart = generate_confidence_bar(result['top_predictions'])

        return render(request, 'recognition/result.html', {
            'prediction': pred_obj,
            'top_predictions': result['top_predictions'],
            'conf_chart': conf_chart,
            'category_label': CATEGORY_CONFIG[category]['classes'],
        })

    return redirect('home')

def train_view(request):
    category = request.GET.get('category', 'food')
    model_name = request.GET.get('model', 'RAFA-Net (ResNet50 + Attention)')

    if request.method == 'POST' or request.GET.get('run'):
        category = request.POST.get('category', category)
        model_name = request.POST.get('model_name', model_name)

        result = train_single_model(model_name, category)

        # Save to DB
        TrainedModel.objects.update_or_create(
            name=model_name, category=category,
            defaults={
                'accuracy': result['accuracy'],
                'precision': result['precision'],
                'recall': result['recall'],
                'f1_score': result['f1_score'],
                'model_file': result['model_file'],
            }
        )

        cm_chart = generate_confusion_matrix_chart(
            result['confusion_matrix'],
            result['class_names'],
            f'Confusion Matrix — {model_name}'
        )
        metrics_chart = generate_metrics_bar_chart(result, f'Performance — {model_name}')
        training_curve = generate_training_curve(model_name, category)

        return render(request, 'recognition/train.html', {
            'trained': True,
            'result': result,
            'model_name': model_name,
            'category': category,
            'cm_chart': cm_chart,
            'metrics_chart': metrics_chart,
            'training_curve': training_curve,
            'categories': list(CATEGORY_CONFIG.keys()),
            'model_choices': list(MODEL_REGISTRY.keys()),
        })

    return render(request, 'recognition/train.html', {
        'trained': False,
        'category': category,
        'categories': list(CATEGORY_CONFIG.keys()),
        'model_choices': list(MODEL_REGISTRY.keys()),
    })

def compare_view(request):
    category = request.GET.get('category', 'food')

    if request.GET.get('run'):
        all_results = train_all_models(category)

        # Save all to DB
        for model_name, res in all_results.items():
            TrainedModel.objects.update_or_create(
                name=model_name, category=category,
                defaults={
                    'accuracy': res['accuracy'],
                    'precision': res['precision'],
                    'recall': res['recall'],
                    'f1_score': res['f1_score'],
                    'model_file': res['model_file'],
                }
            )

        acc_chart = generate_model_comparison_chart(all_results, 'accuracy')
        f1_chart = generate_model_comparison_chart(all_results, 'f1_score')
        multi_chart = generate_multi_metric_comparison(all_results)
        radar_chart = generate_radar_chart(all_results)
        pie_chart = generate_class_distribution_pie(category)

        # Best model
        best_name = max(all_results, key=lambda k: all_results[k]['accuracy'])
        best_result = all_results[best_name]

        # Confusion matrix for best
        cm_chart = generate_confusion_matrix_chart(
            best_result['confusion_matrix'],
            best_result['class_names'],
            f'Best Model: {best_name}'
        )

        summary = [
            {
                'name': name,
                'accuracy': res['accuracy'],
                'precision': res['precision'],
                'recall': res['recall'],
                'f1_score': res['f1_score'],
            }
            for name, res in all_results.items()
        ]
        summary.sort(key=lambda x: x['accuracy'], reverse=True)

        return render(request, 'recognition/compare.html', {
            'done': True,
            'category': category,
            'categories': list(CATEGORY_CONFIG.keys()),
            'acc_chart': acc_chart,
            'f1_chart': f1_chart,
            'multi_chart': multi_chart,
            'radar_chart': radar_chart,
            'pie_chart': pie_chart,
            'cm_chart': cm_chart,
            'summary': summary,
            'best_model': best_name,
        })

    # Load from DB if available
    db_models = TrainedModel.objects.filter(category=category)
    return render(request, 'recognition/compare.html', {
        'done': False,
        'category': category,
        'categories': list(CATEGORY_CONFIG.keys()),
        'db_models': db_models,
    })

def dashboard(request):
    all_preds = PredictionResult.objects.all()
    trained = TrainedModel.objects.all()
    cat_counts = {}
    for cat in CATEGORY_CONFIG:
        cat_counts[cat] = all_preds.filter(category_type=cat).count()
    return render(request, 'recognition/dashboard.html', {
        'all_predictions': all_preds[:20],
        'trained_models': trained,
        'total_predictions': all_preds.count(),
        'cat_counts': cat_counts,
        'categories': list(CATEGORY_CONFIG.keys()),
    })


def predict_page(request):
    how_it_works_steps = [
        'Upload your image',
        'Select the recognition category',
        'RAFA-Net preprocesses & resizes to 224×224',
        'ResNet50 backbone extracts deep features',
        'Region Attention highlights key areas',
        'Classifier outputs top-3 predictions',
    ]
    return render(request, 'recognition/predict.html', {
        'categories': list(CATEGORY_CONFIG.keys()),
        'how_it_works_steps': how_it_works_steps,
    })
