from django.db import models

class PredictionResult(models.Model):
    CATEGORY_CHOICES = [
        ('food', 'Food Item'),
        ('plant', 'Plant Disease'),
        ('pest', 'Insect Pest'),
    ]
    image = models.ImageField(upload_to='uploads/', null=True, blank=True)
    image_name = models.CharField(max_length=255, default='uploaded_image')
    category_type = models.CharField(max_length=50, choices=CATEGORY_CHOICES)
    predicted_label = models.CharField(max_length=200)
    confidence = models.FloatField()
    model_used = models.CharField(max_length=100, default='RAFA-Net')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.category_type} - {self.predicted_label} ({self.confidence:.1f}%)"

class TrainedModel(models.Model):
    name = models.CharField(max_length=100)
    category = models.CharField(max_length=50)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    epochs = models.IntegerField(default=10)
    model_file = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.accuracy:.2f}% acc)"
