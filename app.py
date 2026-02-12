from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# ==========================================
# 1. LOAD THE BRAINS 🧠
# ==========================================
print("🔄 Loading Models...")
model = joblib.load('agri_model.pkl')
scaler = joblib.load('agri_scaler.pkl')
le = joblib.load('label_encoder.pkl')
print("✅ Models Loaded Successfully!")

# ==========================================
# 2. THE IMAGE DATABASE 📸
# ==========================================
# These are permanent Wikimedia Commons links. They will NOT change or be random.
crop_images = {
    'rice': 'https://i.ibb.co/VW90VbX1/shutterstock-1415318663-scaled.jpg',
    'maize': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/08/Maize_plants_in_fruit.jpg/800px-Maize_plants_in_fruit.jpg',
    'chickpea': 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Chickpeas_in_pod.jpg/800px-Chickpeas_in_pod.jpg',
    'kidneybeans': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/04/Kidney_beans.jpg/800px-Kidney_beans.jpg',
    'pigeonpeas': 'https://i.ibb.co/kztkbbz/download.jpg',
    'mothbeans': 'https://upload.wikimedia.org/wikipedia/commons/thumb/f/f7/Moth_bean_seeds.jpg/800px-Moth_bean_seeds.jpg',
    'mungbean': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/87/Mung_bean_transparent.png/800px-Mung_bean_transparent.png',
    'blackgram': 'https://upload.wikimedia.org/wikipedia/commons/thumb/c/c2/Black_gram_bean.jpg/800px-Black_gram_bean.jpg',
    'lentil': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8b/Lens_culinaris_beans.jpg/800px-Lens_culinaris_beans.jpg',
    'pomegranate': 'https://upload.wikimedia.org/wikipedia/commons/thumb/9/90/Pomegranate_fruit_03.jpg/800px-Pomegranate_fruit_03.jpg',
    'banana': 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Bananas.jpg/800px-Bananas.jpg',
    'mango': 'https://upload.wikimedia.org/wikipedia/commons/thumb/9/90/Hapus_Mango.jpg/800px-Hapus_Mango.jpg',
    'grapes': 'https://upload.wikimedia.org/wikipedia/commons/thumb/b/bb/Table_grapes_on_white.jpg/800px-Table_grapes_on_white.jpg',
    'watermelon': 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/40/Watermelons.jpg/800px-Watermelons.jpg',
    'muskmelon': 'https://upload.wikimedia.org/wikipedia/commons/thumb/d/d4/Cantaloupe_and_canary_melon.jpg/800px-Cantaloupe_and_canary_melon.jpg',
    'apple': 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Red_Apple.jpg/800px-Red_Apple.jpg',
    'orange': 'https://upload.wikimedia.org/wikipedia/commons/thumb/c/c4/Orange-Fruit-Pieces.jpg/800px-Orange-Fruit-Pieces.jpg',
    'papaya': 'https://upload.wikimedia.org/wikipedia/commons/thumb/6/6b/Papaya_cross_section_BNC.jpg/800px-Papaya_cross_section_BNC.jpg',
    'coconut': 'https://upload.wikimedia.org/wikipedia/commons/thumb/f/f1/Coconut_tree_%28Cocos_nucifera%29_kz03.jpg/800px-Coconut_tree_%28Cocos_nucifera%29_kz03.jpg',
    'cotton': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/88/Cotton_plant.jpg/800px-Cotton_plant.jpg',
    'jute': 'https://upload.wikimedia.org/wikipedia/commons/thumb/b/b2/Jute_field_in_Bangladesh.jpg/800px-Jute_field_in_Bangladesh.jpg',
    'coffee': 'https://upload.wikimedia.org/wikipedia/commons/thumb/c/c5/Coffea_arabica_fruits.jpg/800px-Coffea_arabica_fruits.jpg'
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # A. Get data
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temp = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # B. Create DataFrame
        input_data = pd.DataFrame([[N, P, K, temp, humidity, ph, rainfall]], 
                                  columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])

        # C. Scale
        input_data_scaled = scaler.transform(input_data)

        # D. Predict
        prediction_number = model.predict(input_data_scaled)
        crop_name = le.inverse_transform(prediction_number)[0] # e.g., 'rice'

        # E. Get Image URL (Safe Lookup)
        # 1. Convert prediction to lowercase ('Rice' -> 'rice')
        # 2. Look it up in the dictionary
        # 3. If not found, show a generic 'Agriculture' image
        image_url = crop_images.get(crop_name.lower(), 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/a3/Eq_it-na_pizza-margherita_sep2005_sml.jpg/800px-Eq_it-na_pizza-margherita_sep2005_sml.jpg')

        print(f"✅ Prediction: {crop_name}")
        print(f"📷 Image URL: {image_url}")

        # F. Return Result
        return render_template('index.html', 
                               prediction_text=f"🌾 Recommended Crop: {crop_name.upper()}",
                               image_url=image_url,
                               N=N, P=P, K=K, temp=temp, humidity=humidity, ph=ph, rainfall=rainfall)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)