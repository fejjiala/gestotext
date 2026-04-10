import tensorflow as tf
import numpy as np

# --- Charger le modèle entraîné ---
model = tf.keras.models.load_model("modele_gestes.keras")

# --- Convertir en TFLite quantisé (int8) ---
# La quantisation réduit la taille du modèle pour tenir dans l'ESP32
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# --- Sauvegarder le fichier .tflite ---
with open("modele.tflite", "wb") as f:
    f.write(tflite_model)

taille = len(tflite_model) / 1024
print(f"modele.tflite généré — taille : {taille:.1f} KB")
print("Ce fichier sera copié dans la mémoire de l'ESP32")

# --- Tester le modèle TFLite ---
interpreter = tf.lite.Interpreter(model_path="modele.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Tester avec un exemple : geste "A"
test_input = np.array([[0.9, 0.9, 0.9, 0.9, 0.1, 5.0, -2.0]], dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])

with open("classes.txt") as f:
    classes = f.read().split(",")

geste_predit = classes[np.argmax(output)]
confiance = np.max(output) * 100
print(f"\nTest geste A → prédit : {geste_predit} ({confiance:.1f}% confiance)")
