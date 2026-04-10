import numpy as np
import pandas as pd
import os

# =====================================================
# TOUTES LES LETTRES + URGENCE + AIDE
# =====================================================

GESTES_FRANCAIS = {
    "A": [0.9, 0.9, 0.9, 0.9, 0.1,  5.0, -2.0],
    "B": [0.0, 0.0, 0.0, 0.0, 0.0,  0.0,  0.0],
    "C": [0.4, 0.5, 0.5, 0.5, 0.4,  3.0,  3.0],
    "D": [0.0, 0.9, 0.9, 0.9, 0.0, -1.0,  1.0],
    "E": [0.8, 0.8, 0.8, 0.8, 0.8,  0.0,  0.0],
    "F": [0.9, 0.0, 0.0, 0.0, 0.0,  2.0, -3.0],
    "G": [0.0, 0.5, 0.9, 0.9, 0.9, -4.0,  0.0],
    "H": [0.0, 0.0, 0.9, 0.9, 0.9,  0.0,  5.0],
    "I": [0.9, 0.9, 0.9, 0.9, 0.0, -2.0, -2.0],
    "J": [0.9, 0.9, 0.9, 0.9, 0.0,  8.0,  8.0],
    "K": [0.0, 0.0, 0.5, 0.9, 0.9,  2.0,  2.0],
    "L": [0.0, 0.0, 0.9, 0.9, 0.9, -3.0, -3.0],
    "M": [0.9, 0.5, 0.5, 0.5, 0.9,  0.0,  2.0],
    "N": [0.9, 0.5, 0.5, 0.9, 0.9,  0.0, -2.0],
    "O": [0.5, 0.5, 0.5, 0.5, 0.5,  4.0,  4.0],
    "P": [0.0, 0.5, 0.5, 0.9, 0.9, -5.0,  0.0],
    "Q": [0.0, 0.5, 0.9, 0.9, 0.9, -5.0, -5.0],
    "R": [0.9, 0.0, 0.0, 0.9, 0.9,  1.0,  1.0],
    "S": [0.9, 0.9, 0.9, 0.9, 0.9,  0.0,  3.0],
    "T": [0.9, 0.5, 0.9, 0.9, 0.9,  3.0,  0.0],
    "U": [0.9, 0.0, 0.0, 0.9, 0.9, -1.0,  0.0],
    "V": [0.9, 0.0, 0.0, 0.9, 0.9,  0.0, -4.0],
    "W": [0.9, 0.0, 0.0, 0.0, 0.9,  0.0,  6.0],
    "X": [0.9, 0.5, 0.9, 0.9, 0.9, -6.0,  0.0],
    "Y": [0.0, 0.9, 0.9, 0.9, 0.0,  7.0,  0.0],
    "Z": [0.9, 0.9, 0.9, 0.9, 0.9, -7.0, -7.0],
    "URGENCE": [1.0, 1.0, 1.0, 1.0, 1.0, 15.0, 15.0],
    "AIDE":    [0.0, 0.0, 0.0, 0.0, 0.0,-15.0,-15.0],
}

GESTES_ANGLAIS = {
    "A": [0.9, 0.8, 0.8, 0.8, 0.1,  4.0, -1.0],
    "B": [0.0, 0.0, 0.0, 0.0, 0.1,  1.0,  0.0],
    "C": [0.3, 0.4, 0.4, 0.4, 0.3,  2.0,  2.0],
    "D": [0.1, 0.9, 0.8, 0.8, 0.1, -2.0,  2.0],
    "E": [0.7, 0.7, 0.7, 0.7, 0.7,  1.0,  1.0],
    "F": [0.8, 0.1, 0.1, 0.1, 0.1,  3.0, -2.0],
    "G": [0.1, 0.4, 0.9, 0.9, 0.9, -3.0,  1.0],
    "H": [0.1, 0.1, 0.8, 0.8, 0.9,  1.0,  4.0],
    "I": [0.9, 0.9, 0.9, 0.8, 0.0, -1.0, -1.0],
    "J": [0.9, 0.9, 0.9, 0.8, 0.0,  7.0,  7.0],
    "K": [0.1, 0.1, 0.4, 0.8, 0.8,  2.0,  3.0],
    "L": [0.1, 0.1, 0.8, 0.8, 0.8, -2.0, -2.0],
    "M": [0.8, 0.4, 0.4, 0.4, 0.8,  1.0,  3.0],
    "N": [0.8, 0.4, 0.4, 0.8, 0.8,  0.0, -1.0],
    "O": [0.4, 0.4, 0.4, 0.4, 0.4,  3.0,  3.0],
    "P": [0.1, 0.4, 0.4, 0.8, 0.8, -4.0,  1.0],
    "Q": [0.1, 0.4, 0.8, 0.8, 0.8, -4.0, -4.0],
    "R": [0.8, 0.1, 0.1, 0.8, 0.8,  2.0,  2.0],
    "S": [0.8, 0.8, 0.8, 0.8, 0.8,  1.0,  2.0],
    "T": [0.8, 0.4, 0.8, 0.8, 0.8,  4.0,  1.0],
    "U": [0.8, 0.1, 0.1, 0.8, 0.8, -1.0,  1.0],
    "V": [0.8, 0.1, 0.1, 0.8, 0.8,  1.0, -3.0],
    "W": [0.8, 0.1, 0.1, 0.1, 0.8,  1.0,  5.0],
    "X": [0.8, 0.4, 0.8, 0.8, 0.8, -5.0,  1.0],
    "Y": [0.1, 0.8, 0.8, 0.8, 0.1,  6.0,  1.0],
    "Z": [0.8, 0.8, 0.8, 0.8, 0.8, -6.0, -6.0],
    "URGENCE": [1.0, 1.0, 1.0, 1.0, 1.0, 15.0, 15.0],
    "AIDE":    [0.0, 0.0, 0.0, 0.0, 0.0,-15.0,-15.0],
}

GESTES_ARABE = {
    "ا": [0.0, 0.9, 0.9, 0.9, 0.9,  0.0,  0.0],
    "ب": [0.9, 0.0, 0.9, 0.9, 0.9,  2.0,  0.0],
    "ت": [0.9, 0.0, 0.0, 0.9, 0.9,  3.0,  1.0],
    "ث": [0.9, 0.0, 0.0, 0.0, 0.9,  4.0,  2.0],
    "ج": [0.5, 0.9, 0.5, 0.9, 0.5,  1.0,  3.0],
    "ح": [0.0, 0.5, 0.9, 0.5, 0.0, -2.0,  2.0],
    "خ": [0.9, 0.5, 0.9, 0.5, 0.9,  0.0, -2.0],
    "د": [0.0, 0.9, 0.0, 0.9, 0.0,  5.0,  0.0],
    "ذ": [0.9, 0.0, 0.9, 0.0, 0.9, -5.0,  0.0],
    "ر": [0.5, 0.5, 0.5, 0.5, 0.5,  6.0,  6.0],
    "ز": [0.5, 0.5, 0.5, 0.5, 0.5, -6.0, -6.0],
    "س": [0.0, 0.0, 0.0, 0.9, 0.9,  0.0,  7.0],
    "ش": [0.0, 0.0, 0.0, 0.0, 0.9,  0.0, -7.0],
    "ص": [0.9, 0.9, 0.0, 0.0, 0.9,  7.0,  0.0],
    "ض": [0.9, 0.9, 0.0, 0.9, 0.0, -7.0,  0.0],
    "ط": [0.0, 0.9, 0.9, 0.0, 0.0,  8.0,  1.0],
    "ظ": [0.0, 0.9, 0.9, 0.0, 0.9, -8.0,  1.0],
    "ع": [0.5, 0.0, 0.5, 0.0, 0.5,  3.0,  8.0],
    "غ": [0.5, 0.0, 0.5, 0.0, 0.5, -3.0, -8.0],
    "ف": [0.0, 0.5, 0.0, 0.5, 0.0,  9.0,  0.0],
    "ق": [0.9, 0.0, 0.5, 0.0, 0.9, -9.0,  0.0],
    "ك": [0.0, 0.0, 0.5, 0.5, 0.9,  4.0,  9.0],
    "ل": [0.9, 0.5, 0.0, 0.5, 0.9,  0.0,  9.0],
    "م": [0.5, 0.9, 0.9, 0.5, 0.0,  5.0, -5.0],
    "ن": [0.0, 0.5, 0.9, 0.9, 0.5, -5.0,  5.0],
    "ه": [0.5, 0.5, 0.9, 0.9, 0.0,  6.0, -3.0],
    "و": [0.9, 0.9, 0.5, 0.5, 0.0, -6.0,  3.0],
    "ي": [0.0, 0.0, 0.9, 0.9, 0.0,  0.0, 10.0],
    "URGENCE": [1.0, 1.0, 1.0, 1.0, 1.0, 15.0, 15.0],
    "AIDE":    [0.0, 0.0, 0.0, 0.0, 0.0,-15.0,-15.0],
}

LANGUES = {
    "francais": GESTES_FRANCAIS,
    "anglais":  GESTES_ANGLAIS,
    "arabe":    GESTES_ARABE,
}

EXEMPLES_PAR_GESTE = 200
COLONNES = ["doigt1","doigt2","doigt3","doigt4","doigt5","gyro_x","gyro_y","label"]


def afficher_progression(langue, gestes):
    fichier = f"dataset_{langue}.csv"
    if not os.path.exists(fichier):
        df = pd.DataFrame(columns=COLONNES)
        df.to_csv(fichier, index=False)

    df = pd.read_csv(fichier)
    print(f"\n--- {langue.upper()} ({len(gestes)} gestes) ---")
    for label in gestes:
        count = len(df[df["label"] == label])
        rempli = min(count, EXEMPLES_PAR_GESTE)
        barre = "█" * (rempli // 10) + "░" * ((EXEMPLES_PAR_GESTE - rempli) // 10)
        print(f"  {label:5} : {barre} {count}/{EXEMPLES_PAR_GESTE}")


def collecter(langue, label, signatures):
    fichier = f"dataset_{langue}.csv"
    if not os.path.exists(fichier):
        pd.DataFrame(columns=COLONNES).to_csv(fichier, index=False)

    rows = []
    for _ in range(EXEMPLES_PAR_GESTE):
        bruit = np.random.normal(0, 0.04, 7)
        valeurs = np.clip(np.array(signatures[label]) + bruit, -20, 20)
        rows.append(list(valeurs) + [label])

    df = pd.read_csv(fichier)
    df = df[df["label"] != label]
    df_nouveau = pd.DataFrame(rows, columns=COLONNES)
    df_final = pd.concat([df, df_nouveau], ignore_index=True)
    df_final.to_csv(fichier, index=False)
    print(f"  '{label}' — {EXEMPLES_PAR_GESTE} exemples sauvegardés dans {fichier}")


def collecter_tout(langue, signatures):
    print(f"\nCollecte complète : {langue.upper()}...")
    for label in signatures:
        collecter(langue, label, signatures)
    print(f"Terminé : {len(signatures) * EXEMPLES_PAR_GESTE} lignes sauvegardées.")


# =====================
# MENU PRINCIPAL
# =====================
print("\n" + "="*55)
print("  COLLECTE DE DONNÉES — GANT INTELLIGENT 3 LANGUES")
print("="*55)
print("Commandes disponibles :")
print("  voir           → état de tous les datasets")
print("  tout           → collecter toutes les langues d'un coup")
print("  francais       → collecter toutes les lettres FR")
print("  anglais        → collecter toutes les lettres EN")
print("  arabe          → collecter toutes les lettres AR")
print("  FR:A           → collecter une lettre précise (ex: FR:A)")
print("  EN:B           → collecter une lettre précise (ex: EN:B)")
print("  AR:ب           → collecter une lettre précise (ex: AR:ب)")
print("  quitter        → arrêter")
print("="*55)

while True:
    choix = input("\nVotre choix : ").strip()

    if choix.lower() == "quitter":
        print("Collecte terminée.")
        print("\nLancez maintenant : python train_3langues.py tout")
        break

    elif choix.lower() == "voir":
        for langue, gestes in LANGUES.items():
            afficher_progression(langue, gestes)

    elif choix.lower() == "tout":
        for langue, gestes in LANGUES.items():
            collecter_tout(langue, gestes)
        print("\nTous les datasets sont complets.")
        print("Lancez maintenant : python train_3langues.py tout")

    elif choix.lower() in LANGUES:
        langue = choix.lower()
        collecter_tout(langue, LANGUES[langue])

    elif ":" in choix:
        parties = choix.split(":", 1)
        code_langue = parties[0].upper()
        label = parties[1].strip()

        map_langue = {"FR": "francais", "EN": "anglais", "AR": "arabe"}

        if code_langue not in map_langue:
            print("Langue inconnue. Utilisez FR, EN ou AR.")
            continue

        langue = map_langue[code_langue]
        if label not in LANGUES[langue]:
            print(f"Geste '{label}' non trouvé dans {langue}.")
            print(f"Gestes disponibles : {', '.join(LANGUES[langue].keys())}")
            continue

        collecter(langue, label, LANGUES[langue])

    else:
        print("Commande non reconnue.")
        print("Tapez 'voir', 'tout', 'francais', 'anglais', 'arabe'")
        print("ou une lettre précise comme FR:A, EN:B, AR:ب")