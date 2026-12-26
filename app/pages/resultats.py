# Page 4 : resultats de l'etude, lus dans results/ par l'API (un chiffre = un CSV du depot)
import pandas as pd
import streamlit as st

from client import appel, entete

entete("Résultats de l'étude", "Tableaux et figures du dépôt, tels qu'ils sont exportés par les expériences")

fichiers = appel("GET", "/resultats")
csv = [f for f in fichiers if f.endswith(".csv") and not f.startswith("manifestes/")]
png = [f for f in fichiers if f.endswith(".png")]


def tableau(fichier):
    return pd.DataFrame(appel("GET", f"/resultats/{fichier}"))


if "go_nogo_2.csv" in csv:
    st.markdown("#### Méthode proposée contre PatchCore d'origine (test, sévérités 1, 3, 5)")
    g = tableau("go_nogo_2.csv")
    moy = g.groupby("configuration")[["auroc", "fpr", "f1"]].mean().reset_index()
    moy.columns = ["Configuration", "AUROC", "Fausses alarmes", "F1"]
    st.dataframe(moy, hide_index=True, width="stretch",
                 column_config={"AUROC": st.column_config.NumberColumn(format="%.3f"),
                                "Fausses alarmes": st.column_config.NumberColumn(format="%.3f"),
                                "F1": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Source : results/go_nogo_2.csv (moyenne des 3 catégories, graine 0). "
               "Les intervalles de confiance sur 3 graines s'ajoutent dès que results/s9/ est disponible.")

sections = [("s9/", "Tableau principal sur 3 graines, avec intervalles de confiance"),
            ("localisation/", "Localisation : AU-PRO et AUROC pixel"),
            ("ablations/", "Ablations"),
            ("systeme/", "Coût : latence et mémoire (QR5)"),
            ("baselines/", "Comparaison à STFPM"),
            ("alerte/", "Alerte de dérive"),
            ("mvtec_ad2/", "Validation externe MVTec AD 2")]
for prefixe, titre in sections:
    dans = [f for f in csv if f.startswith(prefixe) and not f.endswith(".gz")]
    if dans:
        st.markdown(f"#### {titre}")
        for f in dans:
            st.caption(f)
            st.dataframe(tableau(f), hide_index=True, width="stretch")

st.divider()
st.markdown("#### Figures")
if png:
    choix = st.selectbox("Figure", png)
    st.image(appel("GET", f"/resultats/{choix}"), width="stretch")
st.markdown("#### Tous les tableaux")
choix = st.selectbox("Tableau", [f for f in csv if not f.endswith(".gz")])
if choix:
    st.dataframe(tableau(choix), width="stretch")
