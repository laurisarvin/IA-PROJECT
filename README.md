# PneumoScan AI — Flask Application v2

Diagnostic Assisté par Transfer Learning sur Imagerie Thoracique
**Master 2 IABD — 2025-2026 — Arvin Lauris Gildas Efoe AMEKOUDJI**

---

## Résultats notebook (nouveau run)

| Modèle | Accuracy | AUC | Sensibilité | F1 |
|--------|----------|-----|-------------|----|
| Baseline CNN | 91.35% | 95.47% | 94.36% | 93.16% |
| ResNet50V2 TL | 91.99% | **97.23%** | 95.90% | 93.73% |
| DenseNet121 TL | 88.14% | 96.10% | 88.72% | 90.34% |
| VGG16 TL | 85.90% | 94.26% | 83.85% | 88.14% |
| EfficientNetB0 TL | 62.50% | 68.29% | 100% ❌ | 76.92% |
| **ResNet50V2 Optuna (FINAL)** | 87.50% | 96.53% | **98.46% ✓** | 90.78% |

**Matrice de confusion finale** : VN=162, FP=72, FN=6, VP=384

**Best params Optuna** : lr=5.138e-05, dropout=0.4314, fine_tune_layers=14

---

## Installation & Lancement

```bash
pip install flask tensorflow pillow numpy opencv-python-headless
mkdir models
cp /path/to/chest_xray_model.keras models/
python app.py
# → http://localhost:5000
```

## Variables d'environnement

```bash
export MODEL_PATH=/chemin/absolu/vers/chest_xray_model.keras
python app.py
```
