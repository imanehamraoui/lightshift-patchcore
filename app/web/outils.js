// Outils communs aux trois pages : appels a l'API, noms affiches, tableaux
const $ = (id) => document.getElementById(id);

const NOMS_CATEGORIE = { bottle: "Bouteille", carpet: "Moquette", hazelnut: "Noisette", grid: "Grille" };
const NOMS_ECLAIRAGE = {
  gamma: "Gamma", luminosite: "Luminosité", contraste: "Contraste",
  temperature: "Température", ombrage: "Ombrage",
};
const NOMS_METHODE = {
  vanilla: "PatchCore seul", B3: "Seuil recalibré seul (B3)",
  B2b: "Alignement seul (B2b)", proposee: "Notre méthode (B2b + B3)",
};
const NOMS_DEFAUT = {
  good: "Pièces normales", broken_large: "Grande casse", broken_small: "Petite casse",
  contamination: "Contamination", color: "Tache de couleur", cut: "Coupure", hole: "Trou",
  metal_contamination: "Débris métallique", thread: "Fil", crack: "Fissure", print: "Marquage",
};

const TITRES = {
  inspection: ["Inspection", "Analysez la pièce et découvrez la décision de chaque méthode."],
  surveillance: ["Surveillance", "La lumière de l'atelier change en cours de route : la courbe de dérive le montre."],
  resultats: ["Résultats", "Les chiffres de l'étude, lus dans les fichiers du projet."],
};
const ICONES = {
  bottle: '<path d="M10 2h4v4l2 4v11a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1V10l2-4z" fill="currentColor"/>',
  carpet: '<path d="M4 4h16v16H4z"/><path d="M8 8h8v8H8zM4 8H2M4 12H2M4 16H2M22 8h-2M22 12h-2M22 16h-2"/>',
  hazelnut: '<path d="M12 21c-5 0-8-4-8-8 0-2 1-4 2-5h12c1 1 2 3 2 5 0 4-3 8-8 8z"/><path d="M5 8c1-4 4-5 7-5s6 1 7 5M12 12v5"/>',
};

const etat = { categorie: null, page: "inspection" };

const nombre = (x, d = 2) => x.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pourcent = (x, d = 1) => nombre(100 * x, d) + "\u202f%";
const condition = (e, n) => (n && e !== "reference" ? `${NOMS_ECLAIRAGE[e] || e}, force ${n}` : "éclairage d'origine");

function montrerErreur(texte) {
  $("erreur").textContent = texte;
  $("erreur").hidden = !texte;
}

function montrerEtat(enLigne) {
  $("etat-api").textContent = enLigne ? "Système en ligne" : "API arrêtée";
  $("etat-api").className = "etat-api " + (enLigne ? "oui" : "non");
}

async function appel(chemin, champs, signal) {
  // champs : objet envoye en formulaire (POST) ; sans champs : GET
  const options = { signal };
  if (champs) {
    options.method = "POST";
    options.body = new FormData();
    for (const [k, v] of Object.entries(champs)) options.body.append(k, v);
  }
  let r;
  try {
    r = await fetch(chemin, options);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    montrerEtat(false);
    throw new Error("L'API ne répond pas. Vérifier que le terminal « uvicorn » est toujours ouvert.");
  }
  montrerEtat(true);
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw new Error(typeof d.detail === "string" ? d.detail : `L'API a renvoyé l'erreur ${r.status}. Le détail est dans son terminal.`);
  }
  return r.json();
}

// la lampe dessinee suit le decalage applique ; les vrais pixels de la piece viennent de l'API
function reglerLampe(cabine, eclairage, niveau) {
  const f = eclairage === "reference" ? 0 : niveau / 5;
  const baisse = { luminosite: 0.8, gamma: 0.6, contraste: 0.4 }[eclairage] || 0;
  const teinte = eclairage === "temperature" ? `255, ${Math.round(200 - 60 * f)}, ${Math.round(120 - 90 * f)}` : "255, 236, 200";
  cabine.style.setProperty("--teinte", teinte);
  cabine.style.setProperty("--eclat", 1 - baisse * f);
  // la salle s'assombrit avec la lampe
  cabine.style.setProperty("--ombre", (0.45 * baisse * f).toFixed(2));
  cabine.style.setProperty("--cote-sombre", eclairage === "ombrage" ? 1 - f : 1);
}

function tableau(colonnes, lignes, classeLigne) {
  // colonnes : [titre, fonction(ligne) -> texte, classe facultative]
  const t = document.createElement("table");
  const tete = t.createTHead().insertRow();
  for (const [titre, , classe] of colonnes) {
    const th = document.createElement("th");
    th.scope = "col"; th.textContent = titre; if (classe === "texte") th.className = classe;
    tete.append(th);
  }
  const corps = t.createTBody();
  for (const l of lignes) {
    const tr = corps.insertRow();
    if (classeLigne) tr.className = classeLigne(l);
    for (const [, valeur, classe] of colonnes) {
      const td = tr.insertCell();
      td.textContent = valeur(l);
      if (classe) td.className = classe;
    }
  }
  return t;
}

// navigation entre les pages (l'adresse garde la page : #surveillance)
const ouvertures = {};
function ouvrir(page) {
  if (!$(page)) page = "inspection";
  etat.page = page;
  for (const s of document.querySelectorAll(".page")) s.hidden = s.id !== page;
  for (const b of document.querySelectorAll("nav button")) {
    if (b.dataset.page === page) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  }
  $("categories").hidden = page === "resultats";
  [$("titre").textContent, $("sous-titre").textContent] = TITRES[page];
  montrerErreur("");
  if (etat.categorie && ouvertures[page]) ouvertures[page]();
}
document.querySelector("nav").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) location.hash = b.dataset.page; });
addEventListener("hashchange", () => ouvrir(location.hash.slice(1)));

async function demarrer() {
  try {
    const liste = await appel("/categories");
    for (const c of liste) {
      const b = document.createElement("button");
      b.innerHTML = ICONES[c.categorie] ? `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONES[c.categorie]}</svg>` : "";
      b.append(NOMS_CATEGORIE[c.categorie] || c.categorie);
      b.onclick = () => choisirCategorie(c.categorie);
      b.dataset.categorie = c.categorie;
      $("categories").append(b);
    }
    choisirCategorie(liste[0].categorie);
  } catch (e) { montrerErreur(e.message); }
}
function choisirCategorie(c) {
  etat.categorie = c;
  // la bouteille est photographiee sur fond blanc : on la detoure a l'ecran (voir style.css)
  document.body.dataset.categorie = c;
  for (const b of $("categories").children) b.setAttribute("aria-pressed", b.dataset.categorie === c);
  ouvrir(location.hash.slice(1) || "inspection");
}
addEventListener("load", demarrer);
