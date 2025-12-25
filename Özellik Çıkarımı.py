from keras.applications import VGG16, ResNet152V2, EfficientNetB4, NASNetLarge, Xception
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import yaml
import os
import numpy as np
from tqdm import tqdm


class Feature_Extraction:
    # Her modelin doğru input boyutu
    MODEL_CONFIGS = {
        "VGG16": {"size": (224, 224), "model_class": VGG16},
        "ResNet152V2": {"size": (224, 224), "model_class": ResNet152V2},
        "Xception": {"size": (299, 299), "model_class": Xception},
        "EfficientNetB4": {"size": (380, 380), "model_class": EfficientNetB4},
        "NASNetLarge": {"size": (331, 331), "model_class": NASNetLarge}
    }

    def __init__(self, param_file="parameter.yaml"):
        self.params = self.load_parameter(param_file)

    @staticmethod
    def load_parameter(param_file):
        """YAML parametrelerini yükle"""
        try:
            with open(param_file, 'r') as ymlfile:
                return yaml.safe_load(ymlfile)
        except FileNotFoundError:
            print(f"⚠️ {param_file} bulunamadı, varsayılan parametreler kullanılıyor")
            return {"include_top": False, "weights": "imagenet", "pooling": "avg"}

    def get_model(self, model_name):
        """Tek bir model oluştur"""
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(f"Model {model_name} desteklenmiyor!")

        config = self.MODEL_CONFIGS[model_name]
        input_shape = config["size"] + (3,)

        # YAML'den gelen parametreleri kopyala
        model_params = self.params.copy()

        # input_shape varsa sil (her model için ayrı hesaplanacak)
        model_params.pop('input_shape', None)

        # Doğru input_shape ile model oluştur
        model_params['input_shape'] = input_shape

        model = config["model_class"](**model_params)
        return model, config["size"]

    def load_images(self, data_dir, target_size, batch_size=32):
        """Görüntüleri batch batch yükle"""
        datagen = ImageDataGenerator(rescale=1. / 255)

        generator = datagen.flow_from_directory(
            data_dir,
            target_size=target_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        return generator


    def extract_features_batched(self, model, generator):
        """Batch batch özellik çıkar (memory-efficient)"""
        features_list = []

        steps = len(generator)

        for i in tqdm(range(steps), desc="Feature extraction"):
            batch_images, _ = next(generator)
            batch_features = model.predict(batch_images, verbose=0)
            features_list.append(batch_features)

        # Tüm batch'leri birleştir
        features = np.vstack(features_list)
        return features

    def save_features(self, features, labels, model_name, output_dir="extracted_features"):
        """Özellikleri kaydet"""
        os.makedirs(output_dir, exist_ok=True)

        feature_path = os.path.join(output_dir, f"{model_name}_features.npy")
        label_path = os.path.join(output_dir, f"{model_name}_labels.npy")

        np.save(feature_path, features)
        np.save(label_path, labels)

        print(f"✅ {model_name}: {features.shape} → {feature_path}")

    def process_all_models(self, data_dir="train", batch_size=32, output_dir="extracted_features"):
        """Tüm modeller için pipeline çalıştır"""
        print(f"📂 Veri klasörü: {data_dir}\n")

        for model_name in self.MODEL_CONFIGS.keys():
            print(f"\n{'=' * 60}")
            print(f"🔄 {model_name} işleniyor...")
            print(f"{'=' * 60}")

            # Model ve doğru input size
            model, target_size = self.get_model(model_name)
            print(f"📐 Input boyutu: {target_size}")

            # Görüntüleri yükle
            generator = self.load_images(data_dir, target_size, batch_size)
            labels = generator.classes

            print(f"Toplam görüntü: {len(labels)}, Sınıf sayısı: {len(generator.class_indices)}")
            features = self.extract_features_batched(model, generator)
            self.save_features(features, labels, model_name, output_dir)

        print(f"\n{'=' * 60}")
        print("🎉 Tüm modeller tamamlandı!")
        print(f"{'=' * 60}")


# Kullanım
if __name__ == "__main__":
    fe = Feature_Extraction(param_file="parameter.yaml")
    fe.process_all_models(
        data_dir="train",
        batch_size=16,
        output_dir="extracted_features"
    )
