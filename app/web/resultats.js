// Page Resultats : aucun chiffre ecrit ici, tout est lu dans results/ par l'API
// chiffres officiels : 3 graines, pli B, intervalles a 95 % (results/s9/, tableau_principal.py)
const NOMS_CONFIG = {
  "vanilla": "PatchCore seul", "vanilla + B3": "Seuil recalibré seul (B3)", "B2b": "Alignement seul (B2b)",
  "B2b + B3": "Notre méthode (B2b + B3)", "B1": "Banque augmentée (B1)", "B1 + B3": "B1 + B3", "B1 + B2b + B3": "B1 + B2b + B3",
  "STFPM": "STFPM seul", "STFPM + B3": "STFPM, seuil recalibré", "AdaBN + B3": "AdaBN, 1re version", "AdaBN complet + B3": "AdaBN corrigé",
};
const NOTRE = "B2b + B3";
const PORTEE = "3 graines, moitié du test réservée aux résultats finaux, forces 1, 3 et 5, intervalles à 95 %.";
const ENONCES = {
  P1: "Notre méthode gagne au moins 3 points de F1 sur PatchCore", P2: "La banque augmentée n'apporte pas de gain de plus",
  P3: "Notre méthode trouve au moins 95 % des défauts", P15: "La méthode tient sur la grille",
};
const intervalle = (x, cle, f) => `${f(x[cle])}  (${f(x[cle + "_ic_bas"])} à ${f(x[cle + "_ic_haut"])})`;
const NOMS_AD2 = { fruit_jelly: "Gelée de fruits", sheet_metal: "Tôle" };
const LUMIERES_AD2 = { tous: "Toutes", regular: "Normale", overexposed: "Surexposée", underexposed: "Sous-exposée", shift_1: "Décalée 1", shift_2: "Décalée 2", shift_3: "Décalée 3" };
// images ajoutees en bas de page : fichier, titre, texte, description
const FIGURES = [
  ["mvtec_ad2/figure_fruit_jelly.png", "La même gelée de fruits sous quatre lumières", "Photos réelles de MVTec AD 2, avec un défaut. Les scores changent peu.", "Gelée de fruits sous quatre lumières"],
  ["mvtec_ad2/figure_sheet_metal.png", "La même tôle sous six lumières", "Photos réelles de MVTec AD 2, avec un défaut.", "Tôle sous six lumières"],
  ["qr3_qr6/planche_echecs.png", "Là où la méthode échoue", "Les pièces le plus souvent mal jugées, toutes lumières et toutes graines confondues.", "Planche des images les plus souvent mal jugées"],
];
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
const COLONNES_TEMPS = [
  ["Pièce", (x) => NOMS_CATEGORIE[x.categorie] || x.categorie], ["Méthode", (x) => NOMS_METHODE[x.methode] || x.methode, "texte"],
  ["Temps médian", (x) => nombre(x.latence_mediane_ms, 1) + " ms"], ["95 % des images sous", (x) => nombre(x.latence_p95_ms, 1) + " ms"],
  ["Écart avec PatchCore", (x) => (x.methode === "vanilla" ? "référence" : nombre(x.ecart_pct, 1) + " %")],
  ["Intervalle", (x) => (x.methode === "vanilla" ? "" : `${nombre(x.ic_bas_pct, 1)} à ${nombre(x.ic_haut_pct, 1)} %`)]];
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
  ["baselines/stfpm_tableau.csv", "Face à une autre méthode : STFPM", "Mêmes images et même réglage du seuil. Nos chiffres diffèrent un peu du premier tableau, car l'ombre simulée dépend du dossier des images.",
    [["Méthode", (x) => NOMS_CONFIG[x.configuration]], ...COLONNES_MESURES], estNotre, (x) => x.categorie === "toutes"],
  ["baselines/comparaison_adabn.csv", "Face à une autre adaptation : AdaBN", "La version corrigée a été décidée après avoir vu le premier résultat. Les deux sont montrées.",
    [["Méthode", (x) => NOMS_CONFIG[x.methode]], ["Fausses alarmes", (x) => pourcent(x.fpr)], ["Défauts trouvés", (x) => pourcent(x.rappel)], ["F1", (x) => nombre(x.f1, 3)],
      ["Écart de F1 avec notre méthode", (x) => intervalle({ d: x.f1_diff, d_ic_bas: x.f1_diff_ic_bas, d_ic_haut: x.f1_diff_ic_haut }, "d", (v) => nombre(v, 3))]],
    null, (x) => x.categorie === "toutes"],
  ["baselines/grid/tableau_grid.csv", "La grille, face aux autres méthodes", "Sur cette texture, PatchCore avec le seuil recalibré reste le plus sûr. AdaBN n'y fonctionne pas, même corrigé.",
    [["Méthode", (x) => NOMS_CONFIG[x.configuration]], ...COLONNES_MESURES], estNotre],
  ["mvtec_ad2/resultats.csv", "De vraies photos sous plusieurs lumières : MVTec AD 2", "Seuil réglé une seule fois, sous la lumière normale. Les deux méthodes manquent beaucoup de défauts, même sous la lumière normale. Très peu de pièces normales par lumière (4 ou 5).",
    [["Pièce", (x) => NOMS_AD2[x.categorie]], ["Lumière", (x) => LUMIERES_AD2[x.eclairage] || x.eclairage, "texte"], ["Méthode", (x) => NOMS_CONFIG[x.methode], "texte"],
      ["Fausses alarmes", (x) => pourcent(x.fpr)], ["Défauts trouvés", (x) => pourcent(x.rappel)], ["AUROC", (x) => nombre(x.auroc, 3)]], null],
  ["s9/verdicts.csv", "Nos prédictions, écrites avant les calculs", "Une prédiction réfutée reste affichée telle quelle.",
    [["Prédiction", (x) => `${x.prediction}. ${ENONCES[x.prediction] || x.enonce}`], ["Verdict", (x) => (x.verdict === "confirmee" || x.confirmee === "confirmee" ? "confirmée" : "réfutée"), "texte"]]],
  ["localisation/localisation.csv", "Localisation des défauts", "AU-PRO jusqu'à 30 % de fausses alarmes, moyenne de 3 graines, intervalle à 95 %.", [
    ["Pièce", (x) => NOMS_CATEGORIE[x.categorie] || x.categorie], ["Éclairage", (x) => condition(x.decalage, x.severite), "texte"],
    ["Méthode", (x) => NOMS_METHODE[x.methode] || x.methode, "texte"], ["AU-PRO", (x) => nombre(x.au_pro, 3)],
    ["Intervalle", (x) => `${nombre(x.au_pro_ic_bas, 3)} à ${nombre(x.au_pro_ic_haut, 3)}`], ["AUROC pixel", (x) => nombre(x.auroc_pixel, 3)]]],
  ["systeme/qr5_alterne_cuda.csv", "Temps par image, avec carte graphique", "Tesla T4. Une image à la fois, 100 passages, méthodes mesurées en alternance.", COLONNES_TEMPS],
  ["systeme/qr5_alterne_cpu.csv", "Temps par image, sans carte graphique", "Ordinateur portable, AMD Ryzen 5 5625U. Une image à la fois, 100 passages, méthodes mesurées en alternance.", COLONNES_TEMPS],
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
    for (const [f, titre, texte, description] of FIGURES) {
      if (!fichiers.includes(f)) continue;
      const d = element("div", "", "carte bloc"), i = new Image();
      i.src = "/resultats/" + f; i.alt = description; i.className = "planche-echecs";
      d.append(element("h2", titre), element("p", texte), i, element("p", "Source : results/" + f, "source"));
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
