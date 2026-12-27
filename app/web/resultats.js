// Page Resultats : aucun chiffre ecrit ici, tout est lu dans results/ par l'API
// chiffres officiels : 3 graines, pli B, intervalles a 95 % (results/s9/, tableau_principal.py)
const NOMS_CONFIG = {
  "vanilla": "PatchCore seul", "vanilla + B3": "Seuil recalibré seul (B3)", "B2b": "Alignement seul (B2b)",
  "B2b + B3": "Notre méthode (B2b + B3)", "B1": "Banque augmentée (B1)", "B1 + B3": "B1 + B3", "B1 + B2b + B3": "B1 + B2b + B3",
};
const NOTRE = "B2b + B3";
const PORTEE = "3 graines, moitié du test réservée aux résultats finaux, forces 1, 3 et 5, intervalles à 95 %.";
const ENONCES = {
  P1: "Notre méthode gagne au moins 3 points de F1 sur PatchCore", P2: "La banque augmentée n'apporte pas de gain de plus",
  P3: "Notre méthode trouve au moins 95 % des défauts", P15: "La méthode tient sur la grille",
};
const intervalle = (x, cle, f) => `${f(x[cle])}  (${f(x[cle + "_ic_bas"])} à ${f(x[cle + "_ic_haut"])})`;
const PLANCHE = "qr3_qr6/planche_echecs.png";
let resultatsCharges = false;

function element(nom, texte, classe) {
  const e = document.createElement(nom);
  if (texte) e.textContent = texte;
  if (classe) e.className = classe;
  return e;
}
function ajouterBloc(titre, texte, colonnes, lignes, source, classeLigne) {
  const d = element("div", "", "carte bloc"), t = element("div", "", "table-large");
  t.append(tableau(colonnes, lignes, classeLigne));
  d.append(element("h2", titre), element("p", texte), t, element("p", source, "source"));
  $("r-suite").append(d);
}

function lot(titre, taux, texte) {
  // 100 carres = 100 pieces, les erreurs en rouge
  const d = element("div"), g = element("div", "", "grille");
  g.setAttribute("aria-hidden", "true");
  for (let i = 0; i < 100; i++) g.append(element("i", "", i < Math.round(100 * taux) ? "faute" : ""));
  d.append(element("h3", titre), g, element("strong", pourcent(taux)), element("span", texte));
  return d;
}

function afficherBilan(lignes) {
  const moities = element("div", "", "moities");
  for (const c of ["vanilla", NOTRE]) {
    const x = lignes.find((l) => l.configuration === c), m = element("div", "", "carte"), lots = element("div", "", "lots");
    lots.append(lot("100 pièces normales", x.fpr, "rejetées à tort"), lot("100 pièces abîmées", 1 - x.rappel, "non détectées"));
    m.append(element("h2", NOMS_CONFIG[c]), lots);
    moities.append(m);
  }
  const note = element("p", `Moyenne de la bouteille, de la moquette et de la noisette. ${PORTEE} Source : results/s9/tableau_principal.csv`, "source");
  note.style.padding = "0 6px";
  $("r-bilan").replaceChildren(moities, note);
}

const COLONNES_MESURES = [
  ["Fausses alarmes", (x) => intervalle(x, "fpr", pourcent)], ["Défauts trouvés", (x) => intervalle(x, "rappel", pourcent)],
  ["F1", (x) => intervalle(x, "f1", (v) => nombre(v, 3))]];
const estNotre = (x) => (x.configuration === NOTRE ? "nous" : "");

// blocs qui apparaissent quand leur CSV arrive dans le depot
const SUITES = [
  ["s9/tableau_principal.csv", "L'apport de chaque étape", "Les fausses alarmes se lisent toujours avec les défauts trouvés.",
    [["Méthode", (x) => NOMS_CONFIG[x.configuration]], ...COLONNES_MESURES], estNotre],
  ["s9/par_categorie.csv", "Pièce par pièce", "Le gain est net sur la moquette. Sur la bouteille, notre méthode manque plus de défauts : une seule image normale atypique fixe le seuil d'une des trois graines.",
    [["Pièce", (x) => NOMS_CATEGORIE[x.categorie]], ["Méthode", (x) => NOMS_CONFIG[x.configuration], "texte"], ...COLONNES_MESURES], estNotre,
    (x) => ["vanilla", "vanilla + B3", NOTRE].includes(x.configuration)],
  ["s9/grid/tableau_principal.csv", "Une texture difficile : la grille", "Ici, l'alignement n'aide pas : le seuil recalibré seul trouve plus de défauts.",
    [["Méthode", (x) => NOMS_CONFIG[x.configuration]], ...COLONNES_MESURES], estNotre],
  ["qr3_qr6/qr3_par_eclairage.csv", "Lumière par lumière", "PatchCore seul contre notre méthode.",
    [["Lumière", (x) => NOMS_ECLAIRAGE[x.decalage] || "Toutes"], ["Méthode", (x) => NOMS_CONFIG[x.configuration], "texte"], ...COLONNES_MESURES], estNotre,
    (x) => ["vanilla", NOTRE].includes(x.configuration)],
  ["s9/verdicts.csv", "Nos prédictions, écrites avant les calculs", "Une prédiction réfutée reste affichée telle quelle.",
    [["Prédiction", (x) => `${x.prediction}. ${ENONCES[x.prediction] || x.enonce}`], ["Verdict", (x) => (x.verdict === "confirmee" || x.confirmee === "confirmee" ? "confirmée" : "réfutée"), "texte"]]],
  ["localisation/localisation.csv", "Localisation des défauts", "AU-PRO jusqu'à 30 % de fausses alarmes, moyenne de 3 graines, intervalle à 95 %.", [
    ["Pièce", (x) => NOMS_CATEGORIE[x.categorie] || x.categorie], ["Éclairage", (x) => condition(x.decalage, x.severite), "texte"],
    ["Méthode", (x) => NOMS_METHODE[x.methode] || x.methode, "texte"], ["AU-PRO", (x) => nombre(x.au_pro, 3)],
    ["Intervalle", (x) => `${nombre(x.au_pro_ic_bas, 3)} à ${nombre(x.au_pro_ic_haut, 3)}`], ["AUROC pixel", (x) => nombre(x.auroc_pixel, 3)]]],
  ["systeme/qr5_alterne_cuda.csv", "Temps par image", "Une image à la fois, 100 passages, méthodes mesurées en alternance.", [
    ["Pièce", (x) => NOMS_CATEGORIE[x.categorie] || x.categorie], ["Méthode", (x) => NOMS_METHODE[x.methode] || x.methode, "texte"],
    ["Temps médian", (x) => nombre(x.latence_mediane_ms, 1) + " ms"],
    ["Écart avec PatchCore", (x) => (x.methode === "vanilla" ? "référence" : nombre(x.ecart_pct, 1) + " %")],
    ["Intervalle", (x) => (x.methode === "vanilla" ? "" : `${nombre(x.ic_bas_pct, 1)} à ${nombre(x.ic_haut_pct, 1)} %`)]]],
];

ouvertures.resultats = async () => {
  if (resultatsCharges) return;
  resultatsCharges = true;
  try {
    const fichiers = await appel("/resultats");
    $("r-suite").replaceChildren();
    if (fichiers.includes("s9/tableau_principal.csv")) afficherBilan(await appel("/resultats/s9/tableau_principal.csv"));
    for (const [f, titre, texte, colonnes, classe, garder] of SUITES) {
      if (!fichiers.includes(f)) continue;
      const lignes = await appel("/resultats/" + f);
      ajouterBloc(titre, texte, colonnes, garder ? lignes.filter(garder) : lignes, `Source : results/${f}`, classe);
    }
    if (fichiers.includes(PLANCHE)) {
      const d = element("div", "", "carte bloc"), i = new Image();
      i.src = "/resultats/" + PLANCHE; i.alt = "Planche des images les plus souvent mal jugées"; i.className = "planche-echecs";
      d.append(element("h2", "Là où la méthode échoue"), element("p", "Les pièces le plus souvent mal jugées, toutes lumières et toutes graines confondues."), i,
        element("p", "Source : results/" + PLANCHE, "source"));
      $("r-suite").append(d);
    }
    const csv = fichiers.filter((f) => f.endsWith(".csv") && !f.startsWith("manifestes/"));
    $("r-fichier").replaceChildren(...csv.map((f) => new Option(f, f)));
    if (csv.length) {
      $("r-fichier").value = csv.includes("s9/comparaisons.csv") ? "s9/comparaisons.csv" : csv[0];
      await afficherFichier();
    }
  } catch (e) { resultatsCharges = false; montrerErreur(e.message); }
};

async function afficherFichier() {
  try {
    const d = await appel("/resultats/" + $("r-fichier").value), max = 200;
    const format = (v, d) => (v === null || v === undefined ? "" : typeof v === "number" ? nombre(v, d) : String(v));
    const colonnes = Object.keys(d[0] || {}).map((c) => {
      const decimales = d.some((x) => typeof x[c] === "number" && !Number.isInteger(x[c])) ? 3 : 0;
      return [c, (x) => format(x[c], decimales), typeof d[0][c] === "string" ? "texte" : ""];
    });
    $("r-table").replaceChildren(tableau(colonnes, d.slice(0, max)));
    if (d.length > max) $("r-table").append(element("p", `${max} premières lignes sur ${d.length}.`, "source"));
  } catch (e) { montrerErreur(e.message); }
}
$("r-fichier").onchange = afficherFichier;
