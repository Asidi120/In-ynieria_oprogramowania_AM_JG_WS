import os
import cv2
import numpy as np
import kagglehub
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from joblib import dump, load
from tkinter import Tk, Button, Label, filedialog
from PIL import Image, ImageTk

# ================= CONFIG =================
IMAGE_SIZE = 128
K = 5

MODEL_PATH = "hog_knn_model.joblib"
SCALER_PATH = "hog_scaler.joblib"

weapon_class_map = {
    'Automatic Rifle': 0, 'Bazooka': 1, 'Grenade Launcher': 2,
    'Handgun': 3, 'Knife': 4, 'Shotgun': 5,
    'SMG': 6, 'Sniper': 7, 'Sword': 8
}
CLASS_NAMES = {v: k for k, v in weapon_class_map.items()}

# ================= HOG =================
def extract_hog(img):
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

# ================= YOLO CROP =================
def extract_crops(img_path, label_path):
    img = cv2.imread(img_path)
    if img is None:
        return []

    h, w, _ = img.shape
    crops = []

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue

        class_id, xc, yc, bw, bh = map(float, parts)

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crops.append((crop, int(class_id)))

    return crops

# ================= LOAD DATA =================
def load_knn_data(images_path, labels_path):
    X, y = [], []

    for file in os.listdir(images_path):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(images_path, file)
        label_path = os.path.join(labels_path, file.rsplit(".", 1)[0] + ".txt")

        if not os.path.exists(label_path):
            continue

        crops = extract_crops(img_path, label_path)

        for crop, class_id in crops:
            crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            features = extract_hog(crop)

            X.append(features)
            y.append(class_id)

    print(f"📊 Liczba próbek (HOG): {len(X)}")
    return np.array(X), np.array(y)

# ================= TRAIN =================
def train_knn(ds_root):
    X, y = load_knn_data(
        os.path.join(ds_root, "train", "images"),
        os.path.join(ds_root, "train", "labels")
    )

    if len(X) == 0:
        raise RuntimeError("❌ Brak danych treningowych")

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    knn = KNeighborsClassifier(n_neighbors=K, weights="distance")
    knn.fit(X, y)

    dump(knn, MODEL_PATH)
    dump(scaler, SCALER_PATH)

    print("✅ HOG + KNN wytrenowany")

# ================= GUI =================
def launch_gui():
    knn = load(MODEL_PATH)
    scaler = load(SCALER_PATH)

    def predict(path):
        img = cv2.imread(path)
        h, w, _ = img.shape

        crop = img[h//4:3*h//4, w//4:3*w//4]  # fallback
        crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        features = extract_hog(crop)
        features = scaler.transform(features.reshape(1, -1))

        probs = knn.predict_proba(features)[0]
        pred = np.argmax(probs)

        return CLASS_NAMES[pred], probs[pred] * 100, probs

    def open_image():
        path = filedialog.askopenfilename()
        if not path:
            return

        label, conf, probs = predict(path)
        result_label.config(text=f"Wykryto: {label} ({conf:.1f}%)")

        top3 = np.argsort(probs)[-3:][::-1]
        details = "\n".join(
            f"{CLASS_NAMES[i]}: {probs[i]*100:.1f}%"
            for i in top3
        )
        details_label.config(text=details)

        img = Image.open(path).resize((300, 300))
        img = ImageTk.PhotoImage(img)
        image_label.config(image=img)
        image_label.image = img

    root = Tk()
    root.title("Rozpoznawanie broni – HOG + KNN")

    Button(root, text="Wybierz zdjęcie", command=open_image).pack(pady=10)
    image_label = Label(root)
    image_label.pack()

    result_label = Label(root, font=("Arial", 14))
    result_label.pack(pady=5)

    details_label = Label(root, font=("Arial", 10))
    details_label.pack()

    root.mainloop()

# ================= MAIN =================
def main():
    path = kagglehub.dataset_download("snehilsanyal/weapon-detection-test")
    ds_root = os.path.join(path, "weapon_detection")

    train_knn(ds_root)
    launch_gui()

if __name__ == "__main__":
    main()
