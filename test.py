# EfficientNetB3_model.load_weights("models/EfficientNetB3_weights.h5")import os
import itertools

import numpy as np
import pandas as pd
import seaborn as sns
sns.set_style('darkgrid')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam, Adamax
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import EfficientNetB3

# ignore the warnings
import warnings
warnings.filterwarnings('ignore')





def conv_block(filters, act='relu'):
    
    block = Sequential()
    block.add(Conv2D(filters, 3, activation=act, padding='same'))
    block.add(Conv2D(filters, 3, activation=act, padding='same'))
    block.add(BatchNormalization())
    block.add(MaxPooling2D())
    
    return block

def dense_block(units, dropout_rate, act='relu'):
    
    block = Sequential()
    block.add(Dense(units, activation=act))
    block.add(BatchNormalization())
    block.add(Dropout(dropout_rate))
    
    return block


from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, BatchNormalization, Dropout
import numpy as np
import cv2





def build_model(img_shape, num_classes):
    base_model = EfficientNetB3(weights='imagenet', include_top=False, input_shape=img_shape, pooling=None)

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = dense_block(128, 0.5)(x)
    x = dense_block(32, 0.2)(x)
    predictions = Dense(num_classes, activation="softmax")(x)  

    model = Model(inputs=base_model.input, outputs=predictions)
    return model

# Define image shape and number of classes
IMG_SHAPE = (224, 224, 3)  # Update if your model uses a different shape
NUM_CLASSES = 3  # Change this to your actual class count

# Build and load weights
EfficientNetB3_model = build_model(IMG_SHAPE, NUM_CLASSES)
EfficientNetB3_model.load_weights("models/EfficientNetB3_weights.h5")
print("Model weights loaded successfully!")



def preprocess_image(image_path):
    img = cv2.imread(image_path)  # Read the image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    img = cv2.resize(img, (224, 224))  # Resize to match model input size
    img = img / 255.0  # Normalize pixel values
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# # Provide the path of the image to predict
# image_path = "static/0ae44a6c-1213-4312-a11b-c7c5d4e585d0___RS_Erly.B 9442 (1).JPG"  # Update with actual image path
# processed_img = preprocess_image(image_path)


# # Get model predictions
# predictions = EfficientNetB3_model.predict(processed_img)
# predicted_class = np.argmax(predictions)
# confidence = np.max(predictions)

# # Define class labels (modify if needed)
# class_labels = ["Early Blight", "Late Blight","Healthy"]
# predicted_label = class_labels[predicted_class]

# print(f"Predicted Disease: {predicted_label}, Confidence: {confidence:.2f}")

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

# # Estimate severity
# severity = estimate_damage(image_path)
# print(f"Estimated Damage: {severity:.2f}%")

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

# # Get severity level and recommended pesticides
# severity_level, recommended_pesticides = get_severity_and_treatment(predicted_label, severity)
# print(f"Severity: {severity_level}")
# print(f"Recommended Pesticides: {', '.join(recommended_pesticides)}")
