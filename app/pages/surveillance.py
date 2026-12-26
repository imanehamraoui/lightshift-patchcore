# Page 3 : surveillance de l'eclairage (alerte de derive, M3)
# Le calcul du seuil d'alerte est fait par experiments/alerte_derive.py (partie d'Imane) ;
# cette page l'affiche et propose la recalibration quand l'alerte se declenche.
import altair as alt
import pandas as pd
import streamlit as st

from client import NOMS_ECLAIRAGE, appel, choix_categorie, choix_eclairage, entete

entete("Surveillance de l'éclairage",
       "Sur une ligne de production simulée, la dérive des statistiques du réseau révèle un changement d'éclairage "
       "avant que les fausses alarmes ne s'accumulent")

categorie = choix_categorie("surv_cat")
st.sidebar.markdown('<div class="ls-etiquette">Changement simulé</div>', unsafe_allow_html=True)
eclairage, niveau = choix_eclairage("surv", defaut="ombrage", avec_reference=False)
n_images = st.sidebar.slider("Images dans le flux", 50, 120, 80, step=10)
changement = st.sidebar.slider("Changement d'éclairage à l'image", 25, n_images - 10, 40)

if st.sidebar.button("Lancer la simulation", type="primary", width="stretch"):
    with st.spinner("Passage des images dans le réseau..."):
        st.session_state["surv"] = appel("POST", "/surveillance", data={
            "categorie": categorie, "eclairage": eclairage, "niveau": niveau,
            "changement": changement, "n_images": n_images})

res = st.session_state.get("surv")
if not res or res["categorie"] != categorie:
    st.markdown('<div class="ls-info">Choisir un changement d\'éclairage, puis « Lancer la simulation ». '
                'Les premières images sont prises sous l\'éclairage de référence, les suivantes sous le nouvel '
                'éclairage. La dérive est calculée sur les 20 dernières images.</div>', unsafe_allow_html=True)
    st.stop()

df = pd.DataFrame({"image": res["image_fin_fenetre"], "derive": res["derive"]})
base = alt.Chart(df).mark_line(color="#1F4E79", strokeWidth=2).encode(
    x=alt.X("image:Q", title="Image du flux (fin de la fenêtre de 20 images)"),
    y=alt.Y("derive:Q", title="Dérive de layer3"))
couches = [base, alt.Chart(pd.DataFrame({"x": [res["changement"]]})).mark_rule(
    color="#6B7684", strokeDash=[4, 3]).encode(x="x:Q")]
if res["seuil_alerte"] is not None:
    couches.append(alt.Chart(pd.DataFrame({"y": [res["seuil_alerte"]]})).mark_rule(color="#B54708").encode(y="y:Q"))
if res["image_alerte"] is not None:
    couches.append(alt.Chart(pd.DataFrame({"x": [res["image_alerte"]]})).mark_rule(color="#A1251B", strokeWidth=2)
                   .encode(x="x:Q"))
st.altair_chart(alt.layer(*couches).properties(height=320), width="stretch")
st.caption("Pointillé gris : changement d'éclairage. Ligne orange : seuil d'alerte. Ligne rouge : alerte.")

cond = NOMS_ECLAIRAGE[res["eclairage"]] + f", sévérité {res['niveau']}"
if res["seuil_alerte"] is None:
    st.markdown('<div class="ls-info">Seuil d\'alerte pas encore disponible : il est choisi sur les sévérités de '
                'validation (2 et 4) par <code>experiments/alerte_derive.py</code> et lu dans '
                '<code>results/alerte/seuil_alerte.json</code>.</div>', unsafe_allow_html=True)
elif res["fausse_alerte"]:
    st.markdown(f'<div class="ls-alerte">Alerte à l\'image {res["image_alerte"]}, avant le changement : '
                'fausse alerte.</div>', unsafe_allow_html=True)
elif res["image_alerte"] is None:
    st.markdown(f'<div class="ls-info">Pas d\'alerte : le changement ({cond}) reste sous le seuil.</div>',
                unsafe_allow_html=True)
else:
    st.markdown(f'<div class="ls-alerte"><b>Éclairage changé</b> ({cond}) : alerte à l\'image '
                f'{res["image_alerte"]}, soit {res["delai"]} images après le changement. '
                'Recalibrer avec 20 images normales.</div>', unsafe_allow_html=True)
    if st.button("Recalibrer maintenant (B2b + B3)", type="primary"):
        with st.spinner("Recalibration..."):
            r = appel("POST", "/calibrate", data={"categorie": categorie, "alpha": 0.05, "eclairage": res["eclairage"],
                                                  "niveau": res["niveau"], "source": "calibration"})
        st.success(f"Seuil recalibré sur {r['n']} images en {r['duree_s']:.1f} s. "
                   "Les inspections suivantes utilisent ce seuil.")
