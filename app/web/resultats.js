// Page Resultats : aucun chiffre ecrit ici, tout est lu dans results/ par l'API
const CONFIGS = [
  // nom affiche, methode dans le CSV, colonnes "seuil_source" ou "b3"
  ["PatchCore seul", "vanilla", "seuil_source"],
  ["Seuil recalibré seul (B3)", "vanilla", "b3"],
  ["Alignement seul (B2b)", "B2b", "seuil_source"],
  ["Notre méthode (B2b + B3)", "B2b", "b3"],
];
const SOURCE = "b2_complet_resultats.csv";
const moyenne = (l, cle) => l.reduce((s, x) => s + x[cle], 0) / l.length;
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
  const chiffres = CONFIGS.map(([nom, m, s]) => {
    const l = lignes.filter((x) => x.methode === m);
    return { nom, fpr: moyenne(l, "fpr_" + s), rappel: moyenne(l, "rappel_" + s), f1: moyenne(l, "f1_" + s) };
  });
  const moities = element("div", "", "moities");
  for (const c of [chiffres[0], chiffres[3]]) {
    const m = element("div", "", "carte"), lots = element("div", "", "lots");
    lots.append(lot("100 pièces normales", c.fpr, "rejetées à tort"), lot("100 pièces abîmées", 1 - c.rappel, "non détectées"));
    m.append(element("h2", c.nom), lots);
    moities.append(m);
  }
  const portee = `Moyenne des 3 catégories, 5 éclairages, forces 1, 3 et 5. Graine 0 seulement, sans intervalle de confiance. Source : results/${SOURCE}`;
  const note = element("p", portee, "source");
  note.style.padding = "0 6px";
  $("r-bilan").replaceChildren(moities, note);
  ajouterBloc("L'apport de chaque étape", "Les fausses alarmes se lisent toujours avec les défauts trouvés.", [
    ["Méthode", (x) => x.nom], ["Fausses alarmes", (x) => pourcent(x.fpr)],
    ["Défauts trouvés", (x) => pourcent(x.rappel)], ["F1", (x) => nombre(x.f1, 3)]],
  chiffres, portee, (x) => (x === chiffres[3] ? "nous" : ""));

  const parLumiere = Object.keys(NOMS_ECLAIRAGE).map((e) => {
    const l = lignes.filter((x) => x.decalage === e), v = l.filter((x) => x.methode === "vanilla"), n = l.filter((x) => x.methode === "B2b");
    return { nom: NOMS_ECLAIRAGE[e], a: moyenne(v, "fpr_seuil_source"), b: moyenne(n, "fpr_b3"), ra: moyenne(v, "rappel_seuil_source"), rb: moyenne(n, "rappel_b3") };
  });
  ajouterBloc("Lumière par lumière", "PatchCore seul contre notre méthode, pour chaque changement.", [
    ["Lumière", (x) => x.nom], ["Fausses alarmes, PatchCore", (x) => pourcent(x.a)], ["Fausses alarmes, notre méthode", (x) => pourcent(x.b)],
    ["Défauts trouvés, PatchCore", (x) => pourcent(x.ra)], ["Défauts trouvés, notre méthode", (x) => pourcent(x.rb)]],
  parLumiere, portee);
}

// blocs qui apparaissent quand leur CSV arrive dans le depot
const SUITES = [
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
    if (fichiers.includes(SOURCE)) afficherBilan((await appel("/resultats/" + SOURCE)).filter((x) => [1, 3, 5].includes(x.severite)));
    for (const [f, titre, texte, colonnes] of SUITES) {
      if (fichiers.includes(f)) ajouterBloc(titre, texte, colonnes, await appel("/resultats/" + f), "Source : results/" + f);
    }
    const csv = fichiers.filter((f) => f.endsWith(".csv") && !f.startsWith("manifestes/"));
    $("r-fichier").replaceChildren(...csv.map((f) => new Option(f, f)));
    if (csv.length) {
      $("r-fichier").value = csv.includes("go_nogo_2.csv") ? "go_nogo_2.csv" : csv[0];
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
