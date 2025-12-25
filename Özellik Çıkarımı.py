from keras.applications import VGG16, ResNet152V2, EfficientNetB4, NASNetLarge, Xception
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import yaml
import os
import numpy as np
from tqdm import tqdm


class Feature_Extraction:
    # Model sınıfları
    MODELS = {
        "VGG16": VGG16,
        "ResNet152V2": ResNet152V2,
        "Xception": Xception,
        "EfficientNetB4": EfficientNetB4,
        "NASNetLarge": NASNetLarge
    }

    def __init__(self, yaml_file="parameter.yaml"):
        with open(yaml_file, 'r') as f:
            self.config = yaml.safe_load(f)

    def get_model(self, model_name):
        """Model oluştur"""
        model_config = self.config['models'][model_name]

        # Model parametreleri
        params = {
            'weights': self.config['weights'],
            'include_top': self.config['include_top'],
            'pooling': self.config['pooling'],
            'input_shape': tuple(model_config['input_shape'])
        }

        # Model oluştur
        model_class = self.MODELS[model_name]
        model = model_class(**params)

        return model, tuple(model_config['target_size'])

    def load_images(self, data_dir, target_size, batch_size=32):
        """Görüntüleri yükle"""
        datagen = ImageDataGenerator(rescale=1. / 255)

        generator = datagen.flow_from_directory(
            data_dir,
            target_size=target_size,
            batch_size=batch_size,
            shuffle=False
        )
        return generator

    def extract_features(self, model, generator):
        """Feature çıkar"""
        features_list = []
        steps = len(generator)

        for _ in tqdm(range(steps), desc="Özellik çıkarılıyor", unit="batch"):
            batch_images, _ = next(generator)
            batch_features = model.predict(batch_images, verbose=0)
            features_list.append(batch_features)

        return np.vstack(features_list)

    def save_features(self, features, labels, model_name, output_dir="extracted_features"):
        """Kaydet"""
        os.makedirs(output_dir, exist_ok=True)

        np.save(f"{output_dir}/{model_name}_features.npy", features)
        np.save(f"{output_dir}/{model_name}_labels.npy", labels)

        print(f" {model_name}: {features.shape}")

    def run(self, data_dir="train", batch_size=16, output_dir="extracted_features"):
        """Tüm modelleri çalıştır"""
        print(f" Veri: {data_dir}\n")

        for model_name in self.config['models'].keys():
            print(f"\n{'=' * 50}")
            print(f" {model_name}")
            print(f"{'=' * 50}")

            # Model oluştur
            model, target_size = self.get_model(model_name)
            print(f" Boyut: {target_size}")

            # Görüntüleri yükle
            generator = self.load_images(data_dir, target_size, batch_size)
            labels = generator.classes
            print(f" Görüntü sayısı: {len(labels)}")

            # Feature çıkar
            features = self.extract_features(model, generator)

            # Kaydet
            self.save_features(features, labels, model_name, output_dir)

        print(f"\n{'=' * 50}")
        print(" Tamamlandı!")
        print(f"{'=' * 50}")


if __name__ == "__main__":
    fe = Feature_Extraction()
    fe.run(
        data_dir="train",
        batch_size=16,
        output_dir="extracted_features"
    )