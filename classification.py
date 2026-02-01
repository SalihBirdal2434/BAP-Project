"""
Beyin Tümörü MR Görüntüleri Sınıflandırma
==========================================
Bu modül, önceden çıkarılmış özellikleri kullanarak çeşitli 
makine öğrenmesi algoritmaları ile sınıflandırma yapar.

Sınıflandırıcılar:
- Random Forest
- K-Nearest Neighbors (KNN)
- Gradient Boosting

Performans Metrikleri:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC (One-vs-Rest)
- Confusion Matrix
- Classification Report
"""

import numpy as np
import os
import json
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class BrainTumorClassifier:
    """Beyin tümörü sınıflandırma sınıfı"""
    
    # Sınıf isimleri ve label mapping
    # Label 0 → glioma, 1 → meningioma, 2 → notumor, 3 → pituitary
    LABEL_MAPPING = {
        0: 'glioma',
        1: 'meningioma', 
        2: 'notumor',
        3: 'pituitary'
    }
    CLASS_NAMES = list(LABEL_MAPPING.values())
    
    # Scaling gerektiren modeller (distance-based models)
    # Not: Şu an sadece tree-based modeller kullanıldığından liste boş
    REQUIRES_SCALING = []
    
    # Sınıflandırıcılar ve hiperparametreleri
    CLASSIFIERS = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5]
            }
        },
        'Naive Bayes': {
            'model': GaussianNB(),
            'params': {}  # Naive Bayes hiperparametre gerektirmez
        }
    }
    
    def __init__(self, features_dir='extracted_features', test_size=0.2):
        self.features_dir = features_dir
        self.test_size = test_size
        self.results = {}
        
    def load_features(self, model_name):
        """Belirtilen modelin özelliklerini yükle ve doğrula"""
        features_path = os.path.join(self.features_dir, f'{model_name}_features.npy')
        labels_path = os.path.join(self.features_dir, f'{model_name}_labels.npy')
        
        if not os.path.exists(features_path) or not os.path.exists(labels_path):
            raise FileNotFoundError(f"{model_name} özellikleri bulunamadı!")
        
        features = np.load(features_path)
        labels = np.load(labels_path)
        
        # Label mapping doğrulaması
        unique_labels = np.unique(labels)
        expected_labels = np.array(list(self.LABEL_MAPPING.keys()))
        
        if not np.array_equal(np.sort(unique_labels), np.sort(expected_labels)):
            print(f"Label değerleri beklenenle uyuşmuyor!")
            print(f"   Bulunan: {unique_labels}")
            print(f"   Beklenen: {expected_labels}")
        
        return features, labels
    
    def validate_label_distribution(self, labels):
        """Label dağılımını doğrula ve raporla"""
        unique, counts = np.unique(labels, return_counts=True)
        distribution = {}
        for label, count in zip(unique, counts):
            class_name = self.LABEL_MAPPING.get(label, f'unknown_{label}')
            distribution[class_name] = int(count)
        return distribution
    
    def preprocess_data(self, features, labels):
        """Veriyi ön işle ve böl (scaling model bazlı yapılacak)"""
        # Veriyi eğitim ve test olarak böl
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, 
            test_size=self.test_size, 
            random_state=42, 
            stratify=labels
        )
        
        # Not: Scaling train_and_evaluate içinde model bazlı yapılacak
        # Tree-based modeller (Random Forest, Gradient Boosting) için scaling gereksiz
        
        return X_train, X_test, y_train, y_test
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test, 
                           classifier_name, use_grid_search=True):
        """
        Tek bir sınıflandırıcıyı eğit ve değerlendir.
        
        Scaling, model tipine göre otomatik uygulanır:
        - SVM, KNN, Logistic Regression → StandardScaler + Model (Pipeline)
        - Random Forest, Gradient Boosting → Sadece Model (tree-based, scaling gereksiz)
        """
        
        clf_config = self.CLASSIFIERS[classifier_name]
        base_model = clf_config['model']
        params = clf_config['params']
        
        # Model bazlı scaling: Pipeline oluştur veya direkt model kullan
        requires_scaling = classifier_name in self.REQUIRES_SCALING
        
        if requires_scaling:
            # Pipeline: Scaler + Classifier
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', base_model)
            ])
            # GridSearch parametrelerini Pipeline formatına çevir
            pipeline_params = {f'classifier__{k}': v for k, v in params.items()}
        else:
            # Tree-based modeller için scaling gereksiz
            pipeline = base_model
            pipeline_params = params
        
        # Reproducibility için StratifiedKFold kullan
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        if use_grid_search:
            # Grid Search ile en iyi parametreleri bul
            grid_search = GridSearchCV(
                pipeline,
                pipeline_params,
                cv=cv,
                scoring='accuracy',
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            # cv_score_train: Bu değer EĞİTİM SETİ üzerindeki CV sonucudur, TEST performansı değil
            cv_score_train = grid_search.best_score_
        else:
            pipeline.fit(X_train, y_train)
            best_model = pipeline
            best_params = {}
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv)
            cv_score_train = cv_scores.mean()
        
        # Test seti üzerinde tahmin yap
        y_pred = best_model.predict(X_test)
        
        # ROC-AUC hesaplama (One-vs-Rest)
        roc_auc = None
        if hasattr(best_model, 'predict_proba'):
            try:
                y_proba = best_model.predict_proba(X_test)
                roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
            except Exception:
                pass  # Bazı modeller için hesaplanamayabilir
        
        # Metrikleri hesapla
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro'),
            'precision_weighted': precision_score(y_test, y_pred, average='weighted'),
            'recall_macro': recall_score(y_test, y_pred, average='macro'),
            'recall_weighted': recall_score(y_test, y_pred, average='weighted'),
            'f1_macro': f1_score(y_test, y_pred, average='macro'),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
            'roc_auc_ovr': roc_auc,  # ROC-AUC (One-vs-Rest, macro average)
            'cv_score_train': cv_score_train,  # Açıkça belirtildi: Eğitim seti CV sonucu
            'scaling_applied': requires_scaling,  # Scaling uygulandı mı?
            'best_params': best_params,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(
                y_test, y_pred, 
                target_names=self.CLASS_NAMES,
                output_dict=True
            )
        }
        
        return metrics, best_model
    
    def run_experiments(self, feature_model_name, classifiers=None, use_grid_search=True):
        """Tüm deneyleri çalıştır"""
        
        print(f"\n{'='*60}")
        print(f" Özellik Modeli: {feature_model_name}")
        print(f"{'='*60}")
        
        # Özellikleri yükle
        features, labels = self.load_features(feature_model_name)
        print(f" Özellik boyutu: {features.shape}")
        print(f" Toplam örnek sayısı: {len(labels)}")
        print(f" Sınıf dağılımı: {np.bincount(labels)}")
        
        # Veriyi ön işle
        X_train, X_test, y_train, y_test = self.preprocess_data(features, labels)
        print(f" Eğitim seti: {len(y_train)}, Test seti: {len(y_test)}")
        
        if classifiers is None:
            classifiers = list(self.CLASSIFIERS.keys())
        
        results = {}
        total_classifiers = len(classifiers)
        
        print(f"\n 📊 Toplam {total_classifiers} sınıflandırıcı eğitilecek...\n")
        
        # Progress bar ile sınıflandırıcıları eğit
        pbar = tqdm(classifiers, desc=" Eğitim İlerlemesi", unit="model", 
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
        for idx, clf_name in enumerate(pbar):
            pbar.set_description(f" → {clf_name} eğitiliyor")
            
            try:
                metrics, model = self.train_and_evaluate(
                    X_train, X_test, y_train, y_test,
                    clf_name, use_grid_search
                )
                results[clf_name] = metrics
                
                print(f"   Accuracy: {metrics['accuracy']:.4f}")
                print(f"   F1-Score (Macro): {metrics['f1_macro']:.4f}")
                print(f"   CV Score (Train): {metrics['cv_score_train']:.4f}")
                if metrics['roc_auc_ovr'] is not None:
                    print(f"   ROC-AUC (OvR): {metrics['roc_auc_ovr']:.4f}")
                if metrics['scaling_applied']:
                    print(f"   ⓘ Scaling uygulandı (distance-based model)")
                else:
                    print(f"   ⓘ Scaling uygulanmadı (tree-based model)")
                
            except Exception as e:
                print(f"   HATA: {str(e)}")
                results[clf_name] = {'error': str(e)}
        
        # Label dağılımını doğrulanmış formatta al
        label_distribution = self.validate_label_distribution(labels)
        
        return results, {
            'train_size': len(y_train),
            'test_size': len(y_test),
            'feature_dim': features.shape[1],
            'total_samples': len(labels),
            'class_distribution': np.bincount(labels).tolist(),
            'validated_distribution': label_distribution,  # Doğrulanmış label mapping ile
            'label_mapping': self.LABEL_MAPPING
        }
    
    def run_all_experiments(self, use_grid_search=True):
        """Tüm özellik modelleri için deneyleri çalıştır"""
        
        # Mevcut özellik dosyalarını bul
        feature_models = []
        for file in os.listdir(self.features_dir):
            if file.endswith('_features.npy'):
                model_name = file.replace('_features.npy', '')
                feature_models.append(model_name)
        
        print(f"\n 🔍 Bulunan özellik modelleri: {feature_models}")
        print(f" 📊 Toplam {len(feature_models)} model × {len(self.CLASSIFIERS)} sınıflandırıcı = {len(feature_models) * len(self.CLASSIFIERS)} deney\n")
        
        all_results = {}
        data_info = {}
        
        # Genel ilerleme göstergesi
        total_experiments = len(feature_models)
        
        for model_idx, model_name in enumerate(feature_models, 1):
            print(f"\n{'='*60}")
            print(f" 📁 [{model_idx}/{total_experiments}] Özellik Modeli: {model_name}")
            print(f"    İlerleme: %{(model_idx-1)*100//total_experiments} tamamlandı")
            print(f"{'='*60}")
            
            try:
                results, info = self.run_experiments(
                    model_name, 
                    use_grid_search=use_grid_search
                )
                all_results[model_name] = results
                data_info[model_name] = info
                
                # Her model bittikten sonra ara sonuçları kaydet (güvenlik için)
                self.results = all_results
                self.data_info = data_info
                self._save_intermediate_results()
                
                print(f"\n ✅ {model_name} tamamlandı! [{model_idx}/{total_experiments}]")
                print(f" 💾 Ara sonuçlar kaydedildi")
            except Exception as e:
                print(f" ❌ HATA ({model_name}): {str(e)}")
                all_results[model_name] = {'error': str(e)}
        
        self.results = all_results
        self.data_info = data_info
        
        return all_results, data_info
    
    def _save_intermediate_results(self, output_path='classification_results_temp.json'):
        """Ara sonuçları kaydet (program çökerse veri kaybını önlemek için)"""
        try:
            output = {
                'timestamp': datetime.now().isoformat(),
                'status': 'in_progress',
                'test_size': self.test_size,
                'class_names': self.CLASS_NAMES,
                'label_mapping': {str(k): v for k, v in self.LABEL_MAPPING.items()},
                'data_info': self.data_info,
                'results': self.results
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
        except Exception:
            pass  # Ara kayıt başarısız olursa sessizce devam et
    
    def get_best_model(self):
        """En iyi modeli bul"""
        best_accuracy = 0
        best_config = None
        
        for feature_model, classifiers in self.results.items():
            for clf_name, metrics in classifiers.items():
                if 'accuracy' in metrics and metrics['accuracy'] > best_accuracy:
                    best_accuracy = metrics['accuracy']
                    best_config = {
                        'feature_model': feature_model,
                        'classifier': clf_name,
                        'accuracy': best_accuracy,
                        'metrics': metrics
                    }
        
        return best_config
    
    def save_results(self, output_path='classification_results.json'):
        """Sonuçları JSON olarak kaydet (label mapping dahil)"""
        
        output = {
            'timestamp': datetime.now().isoformat(),
            'test_size': self.test_size,
            'class_names': self.CLASS_NAMES,
            'label_mapping': {str(k): v for k, v in self.LABEL_MAPPING.items()},  # Label mapping sakla
            'data_info': self.data_info,
            'results': self.results,
            'best_model': self.get_best_model()
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"\n Sonuçlar kaydedildi: {output_path}")
        
        return output


def print_summary_table(results):
    """Özet tablo yazdır"""
    
    print("\n" + "="*100)
    print(" SONUÇ ÖZETİ")
    print("="*100)
    
    # Başlık
    print(f"\n{'Özellik Modeli':<20} {'Sınıflandırıcı':<20} {'Accuracy':<10} {'F1-Score':<10} {'CV (Train)':<12} {'ROC-AUC':<10} {'Scaling':<8}")
    print("-" * 100)
    
    for feature_model, classifiers in results.items():
        for clf_name, metrics in classifiers.items():
            if 'accuracy' in metrics:
                roc_auc_str = f"{metrics['roc_auc_ovr']:.4f}" if metrics.get('roc_auc_ovr') else "N/A"
                scaling_str = "✓" if metrics.get('scaling_applied', True) else "✗"
                print(f"{feature_model:<20} {clf_name:<20} "
                      f"{metrics['accuracy']:.4f}     "
                      f"{metrics['f1_macro']:.4f}     "
                      f"{metrics['cv_score_train']:.4f}       "
                      f"{roc_auc_str:<10} "
                      f"{scaling_str}")
    
    print("-" * 100)


if __name__ == "__main__":
    
    print("\n" + "="*60)
    print(" BEYİN TÜMÖRÜ SINIFLANDIRMA SİSTEMİ")
    print(" MR Görüntülerinden Otomatik Tümör Tespiti")
    print("="*60)
    
    # Sınıflandırıcıyı oluştur
    classifier = BrainTumorClassifier(
        features_dir='extracted_features',
        test_size=0.2
    )
    
    # Sadece Naive Bayes'i çalıştır (hız için)
    # Tüm sınıflandırıcıları çalıştırmak için: classifiers_to_run = None
    classifiers_to_run = ['Naive Bayes']
    
    # Tüm özellik modelleri için deneyleri çalıştır
    all_results = {}
    data_info = {}
    
    # Mevcut özellik dosyalarını bul
    feature_models = []
    for file in os.listdir(classifier.features_dir):
        if file.endswith('_features.npy'):
            model_name = file.replace('_features.npy', '')
            feature_models.append(model_name)
    
    print(f"\n 🔍 Bulunan özellik modelleri: {feature_models}")
    print(f" 📊 Çalıştırılacak sınıflandırıcılar: {classifiers_to_run}")
    print(f" 📊 Toplam {len(feature_models)} model × {len(classifiers_to_run)} sınıflandırıcı = {len(feature_models) * len(classifiers_to_run)} deney\n")
    
    for model_idx, model_name in enumerate(feature_models, 1):
        try:
            results, info = classifier.run_experiments(
                model_name,
                classifiers=classifiers_to_run,  # Sadece belirtilen sınıflandırıcıları çalıştır
                use_grid_search=False  # Naive Bayes için GridSearch gereksiz
            )
            all_results[model_name] = results
            data_info[model_name] = info
            
            # Ara sonuçları kaydet
            classifier.results = all_results
            classifier.data_info = data_info
            classifier._save_intermediate_results()
            
        except Exception as e:
            print(f" ❌ HATA ({model_name}): {str(e)}")
            all_results[model_name] = {'error': str(e)}
    
    classifier.results = all_results
    classifier.data_info = data_info
    
    # Özet tabloyu yazdır
    print_summary_table(all_results)
    
    # En iyi modeli göster
    best = classifier.get_best_model()
    if best:
        print(f"\n EN İYİ MODEL:")
        print(f"   Özellik Modeli: {best['feature_model']}")
        print(f"   Sınıflandırıcı: {best['classifier']}")
        print(f"   Accuracy: {best['accuracy']:.4f}")
        print(f"   En İyi Parametreler: {best['metrics']['best_params']}")
    
    # Sonuçları kaydet
    output = classifier.save_results('classification_results.json')
    
    print("\n" + "="*60)
    print(" İŞLEM TAMAMLANDI!")
    print("="*60)
