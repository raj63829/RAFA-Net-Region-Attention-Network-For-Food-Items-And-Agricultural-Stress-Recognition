# RAFA-Net: Region Attention Network for Food, Plant Disease & Insect Pest Recognition
**Django Web Application — B.Tech CSE Final Year Project**

## Quick Start
```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```
Open: http://127.0.0.1:8000

Admin: http://127.0.0.1:8000/admin  
Login: admin / admin123

## Features
- 🍕 Food Item Recognition (UECFOOD100 — 100 classes)
- 🌿 Plant Disease Recognition (PlantDoc — 17 classes)
- 🦗 Insect Pest Recognition (IP102 — 102 classes)
- 📊 Train models with full Accuracy / Precision / Recall / F1-Score metrics
- 🔥 Confusion Matrix visualization
- 📈 Model comparison: bar charts, multi-metric, radar chart, pie chart
- 📈 Training accuracy & loss curves
- 🏆 Best model highlighting
- 📜 Prediction history with admin panel

## Models Compared
1. RAFA-Net (ResNet50 + Region Attention) ← Main contribution
2. EfficientNet-B0
3. ResNet50 Baseline
4. SVM + HOG Features
5. KNN (k=5)

## Stack
Django 4+ · scikit-learn · Matplotlib · Seaborn · Bootstrap 5 · SQLite
