import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
import json
import sys

# Lancer avec : python train_3langues.py francais
# ou           : python train_3langues.py anglais
# ou           : python train_3langues.py arabe
# ou           : python train_3langues.py tout

def entrainer(langue):
    print(f"\n{'='*50}")
    print(f"Entraînement modèle : {langue.upper()}")
    print(f"{'='*50}")

    # Charger dataset
    fichier = f"dataset_{langue}.csv"
    try:
        df = pd.read_csv(fichier)
    except FileNotFoundError:
        print(f"Erreur : {fichier} introuvable. Lancez d'abord simulate_3langues.py")
        return

    X = df[["doigt1","doigt2","doigt3","doigt4","doigt5","gyro_x","gyro_y"]].values
    y = df["label"].values

    # Encoder les labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    nb_classes = len(encoder.classes_)
    print(f"Gestes : {list(encoder.classes_)}")

    # Sauvegarder les classes
    with open(f"classes_{langue}.json", "w", encoding="utf-8") as f:
        json.dump(list(encoder.classes_), f, ensure_ascii=False)
    print(f"Classes sauvegardées : classes_{langue}.json")

    # Diviser train / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42)

    # Construire le modèle
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(7,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(nb_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Entraîner
    model.fit(
        X_train, y_train,
        epochs=60,
        batch_size=16,
        validation_data=(X_test, y_test),
        verbose=1
    )

    # Évaluer
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nPrécision finale {langue} : {accuracy * 100:.1f}%")

    # Sauvegarder keras
    model.save(f"modele_{langue}.keras")

    # Convertir en TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(f"modele_{langue}.tflite", "wb") as f:
        f.write(tflite_model)

    taille = len(tflite_model) / 1024
    print(f"Fichier généré : modele_{langue}.tflite ({taille:.1f} KB)")

    # Test rapide
    interpreter = tf.lite.Interpreter(model_path=f"modele_{langue}.tflite")
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    test_input = np.array([X_test[0]], dtype=np.float32)
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    predit = encoder.classes_[np.argmax(output)]
    reel   = encoder.classes_[y_test[0]]
    print(f"Test : réel={reel} → prédit={predit} ({np.max(output)*100:.1f}% confiance)")

    return accuracy

# =====================
# LANCEMENT
# =====================
if __name__ == "__main__":
    choix = sys.argv[1] if len(sys.argv) > 1 else "tout"
    langues = ["francais", "anglais", "arabe"]

    if choix == "tout":
        resultats = {}
        for langue in langues:
            acc = entrainer(langue)
            if acc: resultats[langue] = acc

        print("\n" + "="*50)
        print("RÉSUMÉ FINAL")
        print("="*50)
        for langue, acc in resultats.items():
            print(f"  {langue:10} : {acc*100:.1f}%")
        print("\nFichiers générés :")
        for langue in langues:
            print(f"  modele_{langue}.tflite")

    elif choix in langues:
        entrainer(choix)
    else:
        print(f"Langue inconnue. Choisissez : {', '.join(langues)} ou tout")