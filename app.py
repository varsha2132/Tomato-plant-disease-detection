from flask import Flask, render_template, request, redirect, url_for
import os
import uuid
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        # Check if image file was uploaded
        if 'image' not in request.files:
            return render_template('predict.html')
        
        file = request.files['image']
        
        # If no file selected, return to prediction page
        if file.filename == '':
            return render_template('predict.html')
        
        if file and allowed_file(file.filename):
            # Generate unique filename to prevent overwrites
            filename = str(uuid.uuid4()) + '_' + secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            # Here you would analyze the image with your ML model
            # For demonstration, we'll use sample results
            
            # Redirect to results page with the image filename
            return redirect(url_for('result', image_filename=file_path))
    
    # If GET request or no valid image uploaded, show the upload form
    return render_template('predict.html')

from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, BatchNormalization, Dropout
import numpy as np
import cv2
from test import *

# # Define image shape and number of classes
# IMG_SHAPE = (224, 224, 3)  # Update if your model uses a different shape
# NUM_CLASSES = 3  # Change this to your actual class count



# def build_model(img_shape, num_classes):
#     base_model = EfficientNetB3(weights='imagenet', include_top=False, input_shape=img_shape, pooling=None)

#     x = base_model.output
#     x = GlobalAveragePooling2D()(x)
#     x = BatchNormalization()(x)
#     x = dense_block(128, 0.5)(x)
#     x = dense_block(32, 0.2)(x)
#     predictions = Dense(num_classes, activation="softmax")(x)  

#     model = Model(inputs=base_model.input, outputs=predictions)
#     return model




# # Build and load weights
# EfficientNetB3_model = build_model(IMG_SHAPE, NUM_CLASSES)
# EfficientNetB3_model.load_weights("models/EfficientNetB3_weights.h5")
# print("Model weights loaded successfully!")


@app.route('/result')
def result():
    # Get the image filename from the URL parameter
    image_filename = request.args.get('image_filename', '')
    
    # Define the full path to the uploaded image
    image_path = image_filename
    
    # Image preprocessing
    def preprocess_image(image_path):
        img = cv2.imread(image_path)  # Read the image
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        img = cv2.resize(img, (224, 224))  # Resize to match model input size
        img = img / 255.0  # Normalize pixel values
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        return img
    
    # Preprocess the image
    processed_img = preprocess_image(image_path)
    
    # Get model predictions
    predictions = EfficientNetB3_model.predict(processed_img)
    predicted_class = np.argmax(predictions)
    confidence = float(np.max(predictions)) * 100
    
    # Define class labels
    class_labels = ["Early Blight", "Late Blight", "Healthy"]
    predicted_label = class_labels[predicted_class]
    
    # Estimate damage severity
    def estimate_damage(image_path):
        img = cv2.imread(image_path)
        img = cv2.resize(img, (224, 224))  # Resize to match model input
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Define lower and upper range for diseased (brown/dark) regions
        lower_brown = np.array([10, 50, 50])  # Adjust for specific dataset
        upper_brown = np.array([30, 255, 255])
        
        mask = cv2.inRange(hsv, lower_brown, upper_brown)  # Create mask for diseased areas
        infected_area = np.sum(mask > 0)  # Count affected pixels
        total_area = img.shape[0] * img.shape[1]  # Total pixels
        
        damage_percentage = (infected_area / total_area) * 100  # Compute severity
        return damage_percentage
    
    # Calculate severity
    severity = estimate_damage(image_path)
    
    # Get treatment recommendations based on disease and severity
    def get_severity_and_treatment(disease, severity):
        if disease == "Late Blight":
            if severity <= 30:
                return "Mild (0-30%)", ["Copper Hydroxide", "Copper Oxychloride"]
            elif severity <= 60:
                return "Moderate (30-60%)", ["Mancozeb + Metalaxyl", "Chlorothalonil"]
            else:
                return "Severe (60-100%)", ["Cyazofamid", "Fluopicolide", "Mandipropamid"]
        
        elif disease == "Early Blight":
            if severity <= 20:
                return "Mild (0-20%)", ["Neem Oil", "Copper Fungicides"]
            elif severity <= 50:
                return "Moderate (20-50%)", ["Azoxystrobin", "Pyraclostrobin", "Mancozeb"]
            else:
                return "Severe (50-100%)", ["Difenoconazole", "Tebuconazole", "Propiconazole"]
        
        return "Healthy", []  # If no disease is detected
    
    # Get severity level and recommended pesticides
    severity_level, recommended_pesticides = get_severity_and_treatment(predicted_label, severity)
    
    # Disease descriptions
    disease_descriptions = {
        "Late Blight": "Late blight is a potentially serious disease of potato and tomato, caused by the fungus Phytophthora infestans. It spreads quickly in wet weather and can cause widespread crop destruction if not treated promptly.",
        "Early Blight": "Early blight is a common fungal disease of tomato plants caused by Alternaria solani. It causes characteristic bull's-eye patterned leaf spots and can lead to defoliation, sun-scalded fruit, and reduced yield.",
        "Healthy": "No disease detected. The plant appears to be healthy."
    }
    
    # Basic treatment steps by disease
    treatment_steps = {
        "Late Blight": [
            "Remove and destroy all infected plant parts",
            "Apply appropriate fungicide: " + ", ".join(recommended_pesticides),
            "Ensure good air circulation around plants",
            "Water at the base of plants to keep foliage dry",
            "Rotate crops in the following season"
        ],
        "Early Blight": [
            "Remove affected leaves immediately",
            "Apply recommended fungicide: " + ", ".join(recommended_pesticides),
            "Mulch around the base of plants",
            "Avoid overhead watering",
            "Space plants for adequate air circulation"
        ],
        "Healthy": [
            "Continue regular monitoring",
            "Maintain good growing practices",
            "Ensure proper watering and fertilization"
        ]
    }
    
    # Prepare data for template
    disease_data = {
        'disease_name': f"Tomato {predicted_label}",
        'confidence': round(confidence, 1),
        'severity': round(severity, 1),
        'severity_level': severity_level,
        'disease_description': disease_descriptions.get(predicted_label, ""),
        'treatment_steps': treatment_steps.get(predicted_label, [])
    }
    
    return render_template('result.html',
                          image_filename=image_filename,
                          disease_name=disease_data['disease_name'],
                          confidence=disease_data['confidence'],
                          severity=disease_data['severity'],
                          severity_level=disease_data['severity_level'],
                          disease_description=disease_data['disease_description'],
                          treatment_steps=disease_data['treatment_steps'],
                          recommended_pesticides=recommended_pesticides)
if __name__ == '__main__':
    app.run(debug=True)