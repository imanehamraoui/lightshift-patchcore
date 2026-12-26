# M2 : interface de demonstration (Streamlit). Lancement : streamlit run app/app.py
# L'interface ne calcule rien : elle appelle l'API (variable LIGHTSHIFT_API, par defaut localhost:8000).
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import style  # noqa: E402

st.set_page_config(page_title="LightShift-PatchCore", layout="wide", initial_sidebar_state="expanded")
style()

pages = st.navigation([
    st.Page("pages/inspection.py", title="Inspection", default=True),
    st.Page("pages/recalibration.py", title="Recalibration"),
    st.Page("pages/surveillance.py", title="Surveillance de l'éclairage"),
    st.Page("pages/resultats.py", title="Résultats de l'étude"),
])
st.sidebar.markdown("**LightShift-PatchCore**  \nDétection d'anomalies robuste aux changements d'éclairage")
st.sidebar.divider()
pages.run()
