# Tomato Disease Detection Web App

This project is a Flask-based web application for detecting tomato leaf diseases using a deep learning model (EfficientNetB3). Users can upload images of tomato leaves, and the app predicts the disease type, estimates severity, and recommends treatment steps.

## Features

- Upload tomato leaf images for disease prediction
- Detect Early Blight, Late Blight, or Healthy leaves
- Estimate severity of infection
- Get recommended pesticides and treatment steps
- Simple web interface

## Project Structure

```
TomatoDisease/
├── app.py
├── test.py
├── models/
│   └── EfficientNetB3_weights.h5
├── templates/
│   ├── index.html
│   ├── predict.html
│   └── result.html
├── static/
│   └── uploads/
│       └── [uploaded images]
└── ...
```

## Setup Instructions

1. **Clone the repository**
   ```
   git clone https://github.com/<your-username>/<repo-name>.git
   cd TomatoDisease/TomatoDisease
   ```

2. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```
   *(Create a `requirements.txt` with packages like Flask, tensorflow, keras, opencv-python, numpy, etc.)*

3. **Run the app**
   ```
   python app.py
   ```

4. **Open in browser**
   ```
   http://127.0.0.1:5000/
   ```

## Usage

- Go to `/predict` to upload a tomato leaf image.
- View prediction results, severity, and treatment recommendations on the `/result` page.

## Model

- The app uses EfficientNetB3 for image classification.
- Model weights are stored in `models/EfficientNetB3_weights.h5`.



**Note:**  
If you encounter issues with missing model weights, ensure `EfficientNetB3_weights.h5` is present in the `models` folder.
