from django.test import TestCase, Client
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile
import os
from django.conf import settings

class RAFAViewsTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_home_page(self):
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Dashboard")

    def test_predict_page(self):
        response = self.client.get(reverse('predict'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Upload Image for Classification")

    def test_train_page(self):
        response = self.client.get(reverse('train'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Configure Training")

    def test_compare_page(self):
        response = self.client.get(reverse('compare'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Compare Models")

    def test_dashboard_page(self):
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Total Predictions")

    def test_prediction_inference_food(self):
        # We find a real food image from the dataset if it exists, or create a mock
        img_path = os.path.join(settings.BASE_DIR, 'datasets', 'UECFOOD100', '18', '11450.jpg')
        if os.path.exists(img_path):
            with open(img_path, 'rb') as f:
                img_data = f.read()
            uploaded_file = SimpleUploadedFile("11450.jpg", img_data, content_type="image/jpeg")
        else:
            # Fallback mock image
            img_data = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82'
            uploaded_file = SimpleUploadedFile("test.png", img_data, content_type="image/png")

        response = self.client.post(
            reverse('predict_run'),
            {'category': 'food', 'image': uploaded_file}
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Predicted Class")
        self.assertContains(response, "Confidence Score")

    def test_prediction_inference_plant(self):
        img_path = os.path.join(settings.BASE_DIR, 'datasets', 'PlantDoc-Dataset-master', 'train', 'Strawberry leaf', '13400strawberry_leaves.jpg')
        if os.path.exists(img_path):
            with open(img_path, 'rb') as f:
                img_data = f.read()
            uploaded_file = SimpleUploadedFile("strawberry_leaf.jpg", img_data, content_type="image/jpeg")
        else:
            # Fallback mock image
            img_data = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82'
            uploaded_file = SimpleUploadedFile("test.png", img_data, content_type="image/png")

        response = self.client.post(
            reverse('predict_run'),
            {'category': 'plant', 'image': uploaded_file}
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Predicted Class")
        self.assertContains(response, "Confidence Score")

