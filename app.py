import os
import time
from flask import Flask, render_template, request, url_for
from ultralytics import YOLO

app = Flask(__name__)

# Load model yang sudah di-training
MODEL_PATH = 'runs/detect/train4/weights/best.pt' 
model = YOLO(MODEL_PATH)

# Buat folder jika belum ada
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "Tidak ada file"
        
        file = request.files['file']
        if file.filename == '':
            return "File tidak dipilih"

        if file:
            # 1. Simpan gambar asli yang diunggah
            original_filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(original_filepath)

            # 2. Lakukan Prediksi
            results = model.predict(source=original_filepath)
            result = results[0] # Ambil hasil pertama
            
            # 3. Cek Status Bahaya (Apakah ada kotak deteksi?)
            num_rip_currents = len(result.boxes)
            is_danger = num_rip_currents > 0

            # 4. Buat nama file unik & simpan gambar hasil plot deteksi
            # Menggunakan time() agar browser tidak melakukan cache pada gambar lama
            filename, ext = os.path.splitext(file.filename)
            result_filename = f"{filename}_result_{int(time.time())}.jpg"
            result_filepath = os.path.join(RESULT_FOLDER, result_filename)
            
            # Simpan langsung objek hasil dari YOLO
            result.save(filename=result_filepath)
            
            # 5. Dapatkan path untuk ditampilkan di web
            result_img_path = url_for('static', filename=f'results/{result_filename}')
            
            return render_template('index.html', 
                                   result_image=result_img_path,
                                   is_danger=is_danger,
                                   num_detected=num_rip_currents)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)