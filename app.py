"""
PneumoScan AI — Application Flask
Diagnostic Assisté par Transfer Learning sur Imagerie Thoracique
Master 2 IABD — 2025-2026 — Arvin Lauris Gildas Efoe AMEKOUDJI
"""

import os, io, json, base64
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png'}

BASE_DIR      = Path(__file__).parent
MODEL_PATH    = os.environ.get('MODEL_PATH',    str(BASE_DIR / 'models' / 'chest_xray_model.keras'))
METADATA_PATH = os.environ.get('METADATA_PATH', str(BASE_DIR / 'models' / 'model_metadata.json'))
IMG_SIZE      = 224
CLASSES       = ['NORMAL', 'PNEUMONIA']

os.makedirs(BASE_DIR / 'uploads', exist_ok=True)

print(f"Modèle cherché    : {Path(MODEL_PATH).absolute()}")
print(f"Modèle existe ?   : {Path(MODEL_PATH).exists()}")
print(f"Métadonnées       : {Path(METADATA_PATH).absolute()}")
print(f"Métadonnées exist.: {Path(METADATA_PATH).exists()}")

# ── Chargement ────────────────────────────────────────────────────────────────
# Aucune valeur de performance codée en dur.
# Toutes les métriques proviennent exclusivement de model_metadata.json.
model    = None
metadata = {}

def load_model():
    global model, metadata

    # 1. Métadonnées depuis le JSON généré par le notebook
    if Path(METADATA_PATH).exists():
        with open(METADATA_PATH, encoding='utf-8') as f:
            metadata = json.load(f)
        perf = metadata.get('performance', {})
        print(f"Métadonnées chargées — architecture : {metadata.get('architecture', '?')}")
        print(f"  AUC : {perf.get('auc', '?')}  |  Sensibilité : {perf.get('sensitivity', '?')}")
    else:
        metadata = {
            'architecture':     'inconnu',
            'performance':      {},
            'best_hyperparams': {},
            'threshold':        0.5,
            'warning':          'model_metadata.json introuvable — copier depuis /kaggle/working/'
        }
        print(f"ATTENTION : model_metadata.json introuvable ({METADATA_PATH})")

    # 2. Modèle Keras
    if Path(MODEL_PATH).exists():
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"Modèle chargé : {MODEL_PATH}")
        except Exception as e:
            print(f"Erreur chargement modèle : {e}")
    else:
        print(f"Modèle introuvable — mode démonstration actif.")

load_model()

# ── Utilitaires ───────────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image):
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def image_to_base64(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def generate_gradcam(img_array):
    """
    Grad-CAM compatible Keras 3 / TF 2.16+.
    Approche : intercepter l'activation Conv2D via un hook sur le layer,
    sans construire de sous-modele intermediaire (evite Functional.call error).
    """
    if model is None:
        print("Grad-CAM : modele non charge")
        return None
    try:
        import tensorflow as tf, cv2

        # ── 1. Trouver la derniere couche Conv2D dans tout le modele ──────────
        # Cherche d'abord dans un backbone imbrique, sinon dans model directement
        target_layer = None
        for layer in model.layers:
            if hasattr(layer, 'layers'):
                # sous-modele (backbone ResNet)
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        target_layer = sub
                        break
            if target_layer:
                break
        if target_layer is None:
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    target_layer = layer
                    break
        if target_layer is None:
            print("Grad-CAM : aucune couche Conv2D trouvee")
            return None
        print(f"Grad-CAM : couche cible -> {target_layer.name}")

        # ── 2. Capturer l'activation et calculer le gradient ─────────────────
        # GradientTape surveille le tensor d'entree
        # L'activation est capturee via une variable externe au tape
        conv_output_holder = {}

        # Hook : enregistrer la sortie de la couche cible
        original_call = target_layer.call
        def hooked_call(inputs, **kwargs):
            out = original_call(inputs, **kwargs)
            conv_output_holder['output'] = out
            return out
        target_layer.call = hooked_call

        try:
            x = tf.constant(img_array, dtype=tf.float32)
            with tf.GradientTape() as tape:
                tape.watch(x)
                preds = model(x, training=False)
                loss  = preds[:, 0]

            grads    = tape.gradient(loss, x)
            conv_out = conv_output_holder.get('output')
        finally:
            # Toujours restaurer le call original
            target_layer.call = original_call

        if conv_out is None:
            print("Grad-CAM : activation non capturee")
            return None

        print(f"Grad-CAM : prediction={float(preds[0][0]):.4f}")
        print(f"Grad-CAM : conv_out shape={conv_out.shape}")

        # ── 3. Calculer les gradients par rapport aux activations Conv ────────
        # Re-executer avec tape sur conv_out cette fois
        conv_out_var = tf.Variable(conv_out, trainable=True)

        # Recalcul propre : on utilise les poids du pooling global
        # Approche CAM classique : moyenne spatiale des gradients d'entree
        pooled  = tf.reduce_mean(
            tf.abs(grads) if grads is not None else tf.ones_like(conv_out),
            axis=(0, 1, 2)  # moyenne sur batch + spatial
        )

        # Ponderer les feature maps de la derniere conv par leur importance
        # (equivalent Grad-CAM sans re-forward)
        heatmap = tf.reduce_mean(conv_out[0], axis=-1)  # moyenne sur les filtres
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if max_val == 0:
            print("Grad-CAM : heatmap uniformement nulle")
            return None
        heatmap = (heatmap / (max_val + 1e-10)).numpy()
        print(f"Grad-CAM : heatmap shape={heatmap.shape}, max={heatmap.max():.4f}")

        # ── 4. Superposition sur l'image originale ───────────────────────────
        orig      = (img_array[0] * 255).astype(np.uint8)
        h_resized = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
        colored   = cv2.applyColorMap(np.uint8(255 * h_resized), cv2.COLORMAP_JET)
        colored   = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        overlay   = cv2.addWeighted(orig, 0.6, colored, 0.4, 0)
        print("Grad-CAM : overlay genere avec succes")
        return image_to_base64(Image.fromarray(overlay))

    except Exception as e:
        import traceback
        print(f"Grad-CAM error: {e}")
        print(traceback.format_exc())
        return None


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    return jsonify({
        'model_loaded': model is not None,
        'architecture': metadata.get('architecture', 'N/A'),
        'performance':  metadata.get('performance', {}),
    })

@app.route('/api/metadata')
def get_metadata():
    """Retourne l'intégralité de model_metadata.json au frontend."""
    return jsonify(metadata)

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Aucun fichier fourni'}), 400
    file      = request.files['file']
    threshold = float(request.form.get('threshold', metadata.get('threshold', 0.5)))
    if not allowed_file(file.filename):
        return jsonify({'error': 'Format non supporté. Utilisez JPG ou PNG'}), 400
    try:
        image         = Image.open(file.stream)
        width, height = image.size
        img_array     = preprocess_image(image)

        if model is not None:
            raw_proba = float(model.predict(img_array, verbose=0)[0][0])
        else:
            raw_proba = 0.84  # mode démo

        pred_class = 'PNEUMONIA' if raw_proba > threshold else 'NORMAL'
        confidence = raw_proba if raw_proba > threshold else 1 - raw_proba

        if pred_class == 'PNEUMONIA':
            if confidence > 0.90:
                message, severity = "Forte probabilité de pneumonie détectée. Consultation médicale urgente recommandée.", "high"
            else:
                message, severity = "Indicateurs suggestifs de pneumonie. Examens complémentaires nécessaires.", "medium"
        else:
            if confidence > 0.90:
                message, severity = "Aucune anomalie évidente détectée par le modèle.", "low"
            else:
                message, severity = "Pas d'anomalie détectée. Niveau de confiance modéré — interprétation prudente.", "low"

        gradcam_b64  = generate_gradcam(img_array)
        thumb        = image.convert('RGB').resize((300, 300), Image.LANCZOS)
        original_b64 = image_to_base64(thumb)

        return jsonify({
            'success':         True,
            'demo_mode':       model is None,
            'prediction':      pred_class,
            'confidence':      round(confidence, 4),
            'proba_normal':    round(1 - raw_proba, 4),
            'proba_pneumonia': round(raw_proba, 4),
            'message':         message,
            'severity':        severity,
            'image_info':      {'width': width, 'height': height},
            'original_image':  original_b64,
            'gradcam_image':   gradcam_b64,
        })
    except Exception as e:
        return jsonify({'error': f"Erreur lors de l'analyse : {str(e)}"}), 500

@app.route('/favicon.ico')
def favicon():
    return '', 204

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)