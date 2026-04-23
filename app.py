import os
import cv2
import pickle
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Load Models ---
# 1. YOLOv8 for Disease Detection (Auto-downloads yolov8n.pt)
try:
    cv_model = YOLO('yolov8n.pt') 
    print("✅ YOLO Model Ready")
except Exception as e:
    print(f"❌ YOLO Load Error: {e}")

# 2. Tabular Models (The ones you just saved!)
try:
    soil_model = pickle.load(open('models/soil_model.pkl', 'rb'))
    yield_model = pickle.load(open('models/yield_model.pkl', 'rb'))
    print("✅ Soil and Yield Models Loaded")
except Exception as e:
    print(f"❌ ML Model Load Error: {e}. Run train_tabular_model.py first.")

# --- Global Camera ---
camera = cv2.VideoCapture(0)

# --- Helper Functions ---
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            results = cv_model(frame, stream=True)
            for r in results:
                frame = r.plot() 
            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

def nlp_bot_response(text):
    text = text.lower()
    if any(word in text for word in ['fertilizer', 'urea', 'npk']):
        return "For general crops, NPK 14-14-14 is standard. Check soil moisture before applying urea."
    if any(word in text for word in ['pest', 'insect', 'bug']):
        return "Try organic Neem oil spray. If symptoms persist, seek targeted chemical treatments."
    return "I'm your AgriBot. Ask me about fertilizers, pests, or irrigation!"

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

# 1. CV Route: Upload & Predict
@app.route('/predict-disease', methods=['POST'])
def predict_disease():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Run YOLO
    results = cv_model(filepath)
    res_filename = 'res_' + filename
    res_path = os.path.join(app.config['UPLOAD_FOLDER'], res_filename)
    
    detected_items = []
    highest_conf = 0
    
    for r in results:
        r.save(filename=res_path) # Save image with bounding boxes
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            detected_items.append(f"{cv_model.names[cls]}")
            if conf > highest_conf:
                highest_conf = conf

    # Matches your frontend: 'disease', 'confidence', 'image_url'
    return jsonify({
        'disease': ", ".join(set(detected_items)) if detected_items else "Leaf Detected",
        'confidence': f"{round(highest_conf * 100, 2)}%",
        'image_url': f"/static/uploads/{res_filename}"
    })

# 2. Live Video Route
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# 3. Soil Analysis Route
@app.route('/predict-soil', methods=['POST'])
def predict_soil():
    data = request.json
    features = pd.DataFrame([[data['N'], data['P'], data['K'], data['pH'], data['Rainfall']]], 
                            columns=['N', 'P', 'K', 'pH', 'Rainfall'])
    prediction = soil_model.predict(features)[0]
    return jsonify({'recommended_crop': str(prediction)})

# 4. Yield Prediction Route
@app.route('/predict-yield', methods=['POST'])
def predict_yield():
    data = request.json
    features = pd.DataFrame([[data['Area'], data['Rainfall']]], columns=['Area_Hectares', 'Rainfall_mm'])
    prediction = yield_model.predict(features)[0]
    return jsonify({'estimated_yield': f"{round(prediction, 2)} Tonnes"})

# 5. NLP Chatbot Route
@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    return jsonify({'response': nlp_bot_response(data['message'])})

if __name__ == '__main__':
    app.run(debug=True, port=5000)