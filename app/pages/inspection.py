# Page 1 : inspection d'une piece, PatchCore d'origine et methode proposee cote a cote
import streamlit as st

from client import (NOMS_ECLAIRAGE, NOMS_METHODE, appel, choix_categorie, choix_eclairage, entete,
                    exemples, image_b64, jauge, miniature, verdict)

entete("Inspection d'une pièce",
       "Le même cliché, sous l'éclairage choisi, analysé par PatchCore d'origine et par la méthode proposée")

categorie = choix_categorie("insp_cat")
st.sidebar.markdown('<div class="ls-etiquette">Pièce à inspecter</div>', unsafe_allow_html=True)
source = st.sidebar.radio("Source", ["Image du jeu de test", "Téléverser une image"], label_visibility="collapsed")

liste = exemples(categorie)
televersee, chemin, info = None, None, None
if source == "Image du jeu de test":
    types = sorted({e["type"] for e in liste}, key=lambda t: (t != "good", t))
    t = st.sidebar.selectbox("Type", types, format_func=lambda x: "Normale" if x == "good" else f"Défaut : {x}")
    candidates = [e for e in liste if e["type"] == t]
    info = st.sidebar.selectbox("Image", candidates, format_func=lambda e: e["chemin"].split("/")[-1])
    chemin = info["chemin"]
else:
    televersee = st.sidebar.file_uploader("Image (PNG ou JPG)", type=["png", "jpg", "jpeg"])

st.sidebar.markdown('<div class="ls-etiquette">Conditions de prise de vue</div>', unsafe_allow_html=True)
eclairage, niveau = choix_eclairage("insp", defaut="ombrage")
methodes = ["vanilla", "proposee"]
with st.sidebar.expander("Méthodes comparées"):
    if st.checkbox("Ajouter B3 seul et B2b seul", value=False):
        methodes = ["vanilla", "B3", "B2b", "proposee"]

if chemin is None and televersee is None:
    st.markdown('<div class="ls-info">Choisir une image dans la barre de gauche.</div>', unsafe_allow_html=True)
    st.stop()

donnees = {"categorie": categorie, "methodes": ",".join(methodes), "eclairage": eclairage, "niveau": niveau}
with st.spinner("Analyse en cours..."):
    if televersee is not None:
        res = appel("POST", "/predict", data=donnees,
                    files={"image": (televersee.name, televersee.getvalue(), televersee.type)})
    else:
        res = appel("POST", "/predict", data={**donnees, "chemin": chemin})

# --- ligne de contexte ---
cal = res.get("calibration")
if cal:
    etat_cal = (f"seuil recalibré sur {cal['n']} images normales sous "
                f"{NOMS_ECLAIRAGE.get(cal['eclairage'], cal['eclairage']).lower()}"
                + (f" (sévérité {cal['niveau']})" if cal["niveau"] else "") + f", α = {cal['alpha']:.0%}")
else:
    etat_cal = "aucune recalibration : la méthode proposée utilise encore le seuil de référence (page Recalibration)"
cond = NOMS_ECLAIRAGE[eclairage] + (f", sévérité {niveau}" if niveau else "")
st.markdown(f'<div class="ls-note">Éclairage simulé : <b>{cond}</b> &nbsp;·&nbsp; {etat_cal} '
            f'&nbsp;·&nbsp; analyse en {res["duree_totale_ms"]:.0f} ms</div>', unsafe_allow_html=True)
st.write("")

# --- image analysee et verite terrain ---
col_img, *col_res = st.columns([1] + [1] * len(res["resultats"]), gap="medium")
with col_img:
    st.markdown('<div class="ls-etiquette">Image vue par le réseau</div>', unsafe_allow_html=True)
    st.image(image_b64(res["image_png"]), width="stretch")
    if info is not None:
        if info["label"] == 1:
            st.markdown(f'<div class="ls-note">Vérité : <b>défaut</b> ({info["type"]})</div>', unsafe_allow_html=True)
            with st.expander("Masque du défaut"):
                st.image(miniature(chemin, 256, masque=True), width="stretch")
        else:
            st.markdown('<div class="ls-note">Vérité : <b>pièce normale</b></div>', unsafe_allow_html=True)

for col, r in zip(col_res, res["resultats"]):
    with col:
        st.markdown(f'<div class="ls-etiquette">{NOMS_METHODE[r["methode"]]}</div>', unsafe_allow_html=True)
        st.image(image_b64(r["carte_png"]), width="stretch")
        st.markdown(verdict(r["anomalie"]), unsafe_allow_html=True)
        jauge(r["score"], r["seuil"])
        if info is not None:
            juste = bool(r["anomalie"]) == bool(info["label"])
            texte = "décision juste" if juste else ("fausse alarme" if info["label"] == 0 else "défaut manqué")
            couleur = "#17603C" if juste else "#A1251B"
            st.markdown(f'<div class="ls-note" style="color:{couleur}">{texte}</div>', unsafe_allow_html=True)

st.write("")
st.markdown('<div class="ls-note">Lecture des cartes : même échelle pour toutes les méthodes. '
            'La couleur apparaît à mi-chemin du seuil ; une zone orange-jaune dépasse le seuil de décision.</div>',
            unsafe_allow_html=True)
