import os
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from typing import Dict, Any

# --- AYARLAR ---
INPUT_DIR = "train"
OUTPUT_DIR = "extracted_features/train"
CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]


def read_image(path: str) -> np.ndarray:
    """
    Resmi okur. Grileştirme fonksiyonu kullanılmaz,
    OpenCV doğrudan gri modda (0 parametresi ile) okur.
    """
    image = cv2.imread(path, 0)

    if image is None:
        raise ValueError(f"Resim okunamadı: {path}")

    return image


def set_parameter(radius: int = 1, method: str = 'uniform') -> Dict[str, Any]:
    """
    LBP parametrelerini ayarlar.
    """
    return {
        "radius": radius,
        "n_points": 8 * radius,
        "method": method
    }


def lbp_generator(image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """
    Parametreleri kullanarak LBP oluşturur.
    """
    lbp = local_binary_pattern(
        image,
        params["n_points"],
        params["radius"],
        params["method"]
    )
    return lbp


def show_and_save_image(image: np.ndarray, original_path: str, output_root: str):
    """
    Oluşan LBP resmini görünür hale getirip (normalize edip) kaydeder.
    """
    filename = os.path.basename(original_path)
    parts = os.path.normpath(original_path).split(os.sep)
    category_folder = parts[-2]

    target_folder = os.path.join(output_root, category_folder)
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    save_path = os.path.join(target_folder, filename.replace('.jpg', '.png').replace('.jpeg', '.png'))

    img_min = image.min()
    img_max = image.max()

    if img_max - img_min != 0:
        normalized_image = ((image - img_min) / (img_max - img_min)) * 255
    else:
        normalized_image = image

    cv2.imwrite(save_path, normalized_image.astype(np.uint8))

if __name__ == "__main__":

    params = set_parameter(radius=1, method="uniform")
    for category in CATEGORIES:
        folder_path = os.path.join(INPUT_DIR, category)

        # Klasör var mı kontrol et
        if not os.path.exists(folder_path):
            print(f"UYARI: Klasör bulunamadı -> {folder_path}")
            continue

        print(f" Kategori İşleniyor: {category}")

        # Dosyaları gez
        files = os.listdir(folder_path)

        for file_name in files:
            if file_name.endswith(('.jpg', '.jpeg', '.png')):

                full_path = os.path.join(folder_path, file_name)

                try:
                    img = read_image(full_path)
                    lbp_result = lbp_generator(img, params)
                    show_and_save_image(lbp_result, full_path, OUTPUT_DIR)
                except Exception as e:
                    print(f" Hata: {e}")

    print(f" TÜM İŞLEM TAMAMLANDI! Toplam {total_count} adet resim başarıyla dönüştürüldü.")
    print(f" Çıktılar '{OUTPUT_DIR}' klasöründe seni bekliyor.")