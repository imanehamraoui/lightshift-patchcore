# M2 : outils communs de l'interface (appels a l'API, mise en forme)
import base64
import os

import requests
import streamlit as st

API = os.environ.get("LIGHTSHIFT_API", "http://localhost:8000")

NOMS_ECLAIRAGE = {"reference": "Référence", "gamma": "Gamma", "luminosite": "Luminosité",
                  "contraste": "Contraste", "temperature": "Température de couleur",
                  "ombrage": "Ombrage", "flou": "Flou", "perspective": "Perspective"}
NOMS_METHODE = {"vanilla": "PatchCore d'origine", "B3": "PatchCore + seuil recalibré (B3)",
                "B2b": "PatchCore + alignement (B2b)", "proposee": "Méthode proposée (B2b + B3)"}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, .stSelectbox, .stRadio { font-family: 'IBM Plex Sans', sans-serif; }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }
h1, h2, h3 { font-weight: 600; letter-spacing: -0.01em; color: #14202E; }
.ls-entete { display:flex; gap:1.5rem; justify-content:space-between; align-items:flex-end;
             border-bottom: 1px solid #D9DEE5; padding-bottom: .8rem; margin-bottom: 1.4rem; }
.ls-entete .titre { font-size: 1.55rem; font-weight: 600; color:#14202E; }
.ls-entete .sous { color:#5B6776; font-size: .92rem; margin-top:.15rem; }
.ls-pastille { white-space:nowrap; display:inline-block; font-family:'IBM Plex Mono', monospace; font-size:.75rem; padding:.22rem .55rem;
               border-radius: 3px; border:1px solid #C9D1DB; color:#3A4655; background:#F4F6F9; margin-left:.4rem; }
.ls-pastille.ok { border-color:#9CC9B0; color:#1E6B45; background:#EEF7F2; }
.ls-pastille.ko { border-color:#E4AAA3; color:#9B2C22; background:#FBEFED; }
.ls-carte { border:1px solid #D9DEE5; border-radius:6px; padding:1rem 1.1rem; background:#FFFFFF; }
.ls-carte h4 { margin:0 0 .6rem 0; font-size:.95rem; font-weight:600; color:#14202E; }
.ls-etiquette { font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:#6B7684; }
.ls-verdict { display:inline-block; font-weight:600; font-size:.85rem; letter-spacing:.06em;
              padding:.3rem .7rem; border-radius:3px; }
.ls-verdict.conforme { background:#E7F4EC; color:#17603C; border:1px solid #A8D5BB; }
.ls-verdict.defaut { background:#FCECE9; color:#A1251B; border:1px solid #EDB1A9; }
.ls-jauge { position:relative; height:8px; background:#EDF0F4; border-radius:4px; margin:.55rem 0 .3rem 0; }
.ls-jauge .rempli { position:absolute; left:0; top:0; bottom:0; border-radius:4px; }
.ls-jauge .seuil { position:absolute; top:-4px; bottom:-4px; width:2px; background:#14202E; }
.ls-chiffres { font-family:'IBM Plex Mono', monospace; font-size:.8rem; color:#3A4655; }
.ls-note { color:#5B6776; font-size:.85rem; }
.ls-alerte { border-left:3px solid #B54708; background:#FFF6ED; padding:.8rem 1rem; color:#7A2E0E; border-radius:2px; }
.ls-info { border-left:3px solid #1F4E79; background:#F1F5FA; padding:.8rem 1rem; color:#1F3550; border-radius:2px; }
[data-testid="stSidebar"] { background:#F4F6F9; border-right:1px solid #D9DEE5; }
</style>
"""


def style():
    st.markdown(STYLE, unsafe_allow_html=True)


def entete(titre, sous_titre):
    etat = sante()
    if etat:
        pastilles = (f'<span class="ls-pastille ok">API en ligne</span>'
                     f'<span class="ls-pastille">{etat["appareil"].upper()}</span>')
    else:
        pastilles = '<span class="ls-pastille ko">API injoignable</span>'
    st.markdown(f'<div class="ls-entete"><div><div class="titre">{titre}</div>'
                f'<div class="sous">{sous_titre}</div></div><div style="flex-shrink:0">{pastilles}</div></div>',
                unsafe_allow_html=True)


@st.cache_data(ttl=10, show_spinner=False)
def sante():
    try:
        return requests.get(f"{API}/health", timeout=3).json()
    except requests.RequestException:
        return None


def appel(methode, chemin, **kwargs):
    # appel a l'API ; en cas d'erreur, message clair dans l'interface et arret de la page
    try:
        r = requests.request(methode, f"{API}{chemin}", timeout=600, **kwargs)
    except requests.RequestException:
        st.error(f"L'API ne répond pas ({API}). Lancer : uvicorn api.main:app --port 8000")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"Erreur {r.status_code} : {detail}")
        st.stop()
    return r.json() if "json" in r.headers.get("content-type", "") else r.content


@st.cache_data(show_spinner=False)
def exemples(categorie):
    return appel("GET", f"/exemples/{categorie}")


@st.cache_data(show_spinner=False)
def miniature(chemin, taille=256, masque=False):
    return appel("GET", "/image", params={"chemin": chemin, "taille": taille, "masque": masque})


def image_b64(b64):
    return base64.b64decode(b64)


def jauge(score, seuil):
    # barre du score ; le trait noir marque le seuil de decision
    if seuil is None:
        st.markdown('<div class="ls-chiffres">seuil infini : aucune décision possible</div>', unsafe_allow_html=True)
        return
    echelle = max(score, seuil) * 1.25
    couleur = "#A1251B" if score > seuil else "#17603C"
    st.markdown(f'<div class="ls-jauge"><div class="rempli" style="width:{100 * score / echelle:.1f}%;'
                f'background:{couleur}"></div><div class="seuil" style="left:{100 * seuil / echelle:.1f}%"></div></div>'
                f'<div class="ls-chiffres">score {score:.2f} &nbsp;|&nbsp; seuil {seuil:.2f}</div>',
                unsafe_allow_html=True)


def verdict(anomalie):
    if anomalie:
        return '<span class="ls-verdict defaut">DÉFAUT DÉTECTÉ</span>'
    return '<span class="ls-verdict conforme">CONFORME</span>'


def choix_categorie(cle="categorie"):
    return st.sidebar.selectbox("Catégorie", ["bottle", "carpet", "hazelnut"], key=cle,
                                format_func=lambda c: {"bottle": "Bouteille (bottle)", "carpet": "Moquette (carpet)",
                                                       "hazelnut": "Noisette (hazelnut)"}[c])


def choix_eclairage(cle, defaut="ombrage", avec_reference=True):
    options = list(NOMS_ECLAIRAGE) if avec_reference else [e for e in NOMS_ECLAIRAGE if e != "reference"]
    e = st.sidebar.selectbox("Éclairage", options, index=options.index(defaut), key=cle + "_type",
                             format_func=NOMS_ECLAIRAGE.get)
    n = 0 if e == "reference" else st.sidebar.select_slider("Sévérité", [1, 2, 3, 4, 5], value=3, key=cle + "_niveau")
    return e, n
