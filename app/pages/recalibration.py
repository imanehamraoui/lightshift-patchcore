# Page 2 : recalibration du seuil (B3) avec quelques images normales du nouvel eclairage
import math

import pandas as pd
import streamlit as st

from client import NOMS_ECLAIRAGE, appel, choix_categorie, choix_eclairage, entete

entete("Recalibration du seuil",
       "Quand l'éclairage change, quelques photos de pièces normales suffisent à recalculer le seuil, sans réentraîner")

categorie = choix_categorie("cal_cat")
st.sidebar.markdown('<div class="ls-etiquette">Nouvel éclairage</div>', unsafe_allow_html=True)
eclairage, niveau = choix_eclairage("cal", defaut="ombrage")
alpha = st.sidebar.radio("Taux de fausses alarmes visé (α)", [0.05, 0.10], format_func=lambda a: f"{a:.0%}",
                         horizontal=True)
n_min = math.ceil(1 / alpha - 1e-9) - 1

etat = next(c for c in appel("GET", "/categories") if c["categorie"] == categorie)

g, d = st.columns([1.15, 1], gap="large")
with g:
    st.markdown("#### Images normales du nouvel éclairage")
    source = st.radio("Source", ["Images de calibration du protocole (calib_b3)", "Téléverser mes images"],
                      label_visibility="collapsed")
    fichiers = []
    if source.startswith("Téléverser"):
        fichiers = st.file_uploader("Images normales", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
        st.caption(f"{len(fichiers)} image(s) ; il en faut au moins {n_min} pour α = {alpha:.0%}.")
        if niveau:
            st.caption("L'éclairage choisi à gauche est appliqué à ces images avant le calcul.")
    else:
        st.caption("Images normales réservées à B3 dans le manifeste : jamais utilisées pour le test. "
                   "L'éclairage choisi à gauche leur est appliqué.")
    lancer = st.button("Recalibrer", type="primary", width="stretch")
    if st.button("Revenir au seuil de référence", width="stretch"):
        appel("POST", "/reinitialiser", data={"categorie": categorie})
        st.rerun()

with d:
    st.markdown("#### Pourquoi au moins %d images ?" % n_min)
    st.markdown(f'<div class="ls-info">Le seuil conforme est le k-ième plus petit score, avec '
                f'k = ⌈(n + 1)(1 − α)⌉. Il n\'existe que si k ≤ n, soit n ≥ {n_min} pour α = {alpha:.0%}. '
                f'La garantie : sous le même éclairage, au plus {alpha:.0%} de pièces normales rejetées en moyenne.'
                f'</div>', unsafe_allow_html=True)

if lancer:
    data = {"categorie": categorie, "alpha": alpha, "eclairage": eclairage, "niveau": niveau}
    with st.spinner("Calcul du nouveau seuil..."):
        if source.startswith("Téléverser"):
            res = appel("POST", "/calibrate", data={**data, "source": "televersement"},
                        files=[("images", (f.name, f.getvalue(), f.type)) for f in fichiers])
        else:
            res = appel("POST", "/calibrate", data={**data, "source": "calibration"})
    st.success(f"Seuil recalibré sur {res['n']} images en {res['duree_s']:.1f} s.")
    etat = next(c for c in appel("GET", "/categories") if c["categorie"] == categorie)

st.write("")
st.markdown("#### Seuils de décision")
if etat["seuils_reference"] is None:
    st.caption("Le modèle de cette catégorie sera chargé à la première inspection ou recalibration.")
else:
    ref, act, cal = etat["seuils_reference"], etat["seuils_actuels"], etat["calibration"]
    tableau = pd.DataFrame({
        "Méthode": ["PatchCore + B3", "Méthode proposée (B2b + B3)"],
        "Seuil de référence": [ref["vanilla"], ref["B2b"]],
        "Seuil actuel": [act["vanilla"], act["B2b"]],
    })
    st.dataframe(tableau, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f")
                                for c in ["Seuil de référence", "Seuil actuel"]})
    if cal:
        cond = NOMS_ECLAIRAGE.get(cal["eclairage"], cal["eclairage"]) + (f", sévérité {cal['niveau']}" if cal["niveau"] else "")
        st.caption(f"Calibration active : {cal['n']} images, {cond}, α = {cal['alpha']:.0%}. "
                   "PatchCore d'origine garde toujours le seuil de référence.")
    else:
        st.caption("Aucune calibration active : tous les seuils sont ceux de l'éclairage de référence.")
