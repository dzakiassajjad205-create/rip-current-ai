from ultralytics import YOLO

# Memuat model dasar YOLOv8 (versi 'nano' yang paling ringan dan cepat)
model = YOLO('yolov8n.pt') 

# Mulai melatih model
# PENTING: Ubah tulisan 'dataset/data.yaml' sesuai dengan lokasi file data.yaml Anda
results = model.train(
    data='dataset/data.yaml', 
    epochs=10, # Jumlah putaran latihan (bisa dinaikkan misal 100 jika butuh lebih akurat)
    imgsz=640  # Ukuran gambar standar YOLO
)