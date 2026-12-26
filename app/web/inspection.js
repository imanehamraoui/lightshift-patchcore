// Page Inspection : deux methodes jugent la meme piece, sous la meme lampe
const insp = {
  categorie: null, exemples: [], piece: null, fichier: null,
  eclairage: "ombrage", niveau: 3, cotes: { g: "vanilla", d: "proposee" },
  resultats: null, calibration: null, requete: null, minuterie: null,
};
const force = () => (insp.eclairage === "reference" ? 0 : insp.niveau);
const memeLumiere = (c) => c && c.eclairage === insp.eclairage && c.niveau === force();

// ---------- lumiere ----------

for (const [cle, nom] of [["reference", "Origine"], ...Object.entries(NOMS_ECLAIRAGE)]) {
  const b = document.createElement("button"), i = new Image();
  i.alt = "";
  b.append(i, nom);
  b.dataset.eclairage = cle;
  b.onclick = () => { insp.eclairage = cle; changerLumiere(); };
  $("lumieres").append(b);
}
$("niveau").oninput = (e) => { insp.niveau = +e.target.value; changerLumiere(); };

function changerLumiere() {
  const origine = insp.eclairage === "reference";
  for (const b of $("lumieres").children) b.setAttribute("aria-pressed", b.dataset.eclairage === insp.eclairage);
  $("niveau").value = insp.niveau;
  $("niveau").disabled = origine;
  $("force").classList.toggle("eteint", origine);
  reglerLampe($("scene"), insp.eclairage, force());
  // on attend que le curseur s'arrete avant de lancer le reseau
  clearTimeout(insp.minuterie);
  insp.minuterie = setTimeout(() => { montrerLumieres(); analyser(); }, 180);
}

// les vignettes montrent la vraie piece sous chaque lumiere, a la force choisie
function montrerLumieres() {
  for (const b of $("lumieres").children) {
    const i = b.firstChild, e = b.dataset.eclairage;
    i.hidden = !insp.piece;
    if (insp.piece) i.src = `/image?taille=208&chemin=${encodeURIComponent(insp.piece.chemin)}` + (e === "reference" ? "" : `&eclairage=${e}&niveau=${insp.niveau}`);
  }
}

// ---------- analyse ----------

async function analyser() {
  if (!insp.piece && !insp.fichier) return;
  if (insp.requete) insp.requete.abort();
  const requete = insp.requete = new AbortController();
  $("plateau").classList.add("calcul");
  const champs = { categorie: insp.categorie, methodes: "vanilla,B3,B2b,proposee", eclairage: insp.eclairage, niveau: force() };
  if (insp.fichier) champs.image = insp.fichier; else champs.chemin = insp.piece.chemin;
  try {
    const r = await appel("/predict", champs, requete.signal);
    if (requete !== insp.requete) return;
    montrerErreur("");
    insp.resultats = Object.fromEntries(r.resultats.map((x) => [x.methode, x]));
    insp.calibration = r.calibration;
    $("vue").src = "data:image/jpeg;base64," + r.vue_jpg;
    afficherCote("g"); afficherCote("d"); afficherRecalage();
  } catch (e) {
    if (e.name !== "AbortError") montrerErreur(e.message);
  } finally {
    if (requete === insp.requete) $("plateau").classList.remove("calcul");
  }
}

const NOMS_COURTS = { vanilla: "PatchCore seul", B3: "B3 seul", B2b: "B2b seul", proposee: "Notre méthode" };

for (const c of ["g", "d"]) {
  const v = $("verdict-" + c);
  v.innerHTML = `<select aria-label="Méthode ${c === "g" ? "de gauche" : "de droite"}"></select><p class="decision"></p>`;
  const s = v.querySelector("select");
  for (const [m, nom] of Object.entries(NOMS_COURTS)) s.add(new Option(nom, m));
  s.value = insp.cotes[c];
  s.onchange = () => { insp.cotes[c] = s.value; if (insp.resultats) afficherCote(c); };
}
function afficherCote(c) {
  const methode = insp.cotes[c], r = insp.resultats[methode], v = $("verdict-" + c);
  $("couche-" + c).src = "data:image/png;base64," + r.couche_png;
  const faux = insp.piece && r.anomalie !== (insp.piece.label === 1);
  v.querySelector(".decision").textContent = (r.anomalie ? "rejetée" : "acceptée") + (faux ? ", par erreur" : "");
  v.classList.toggle("faux", Boolean(faux));
  v.classList.toggle("rebut", r.anomalie); v.classList.toggle("bon", !r.anomalie);

}

// ---------- recalibration ----------

function afficherRecalage() {
  // une fois la limite reglee pour cette lumiere, le bouton laisse la place a une phrase
  const c = insp.calibration, faite = Boolean(memeLumiere(c));
  $("recalibrer").hidden = faite;
  $("etat-calibration").textContent = faite ? `Adaptée à cette lumière avec ${c.n} pièces normales.` : c ? `Adaptée à une autre lumière : ${condition(c.eclairage, c.niveau)}.` : "";
  $("reinitialiser").hidden = !c;
}

$("recalibrer").onclick = async () => {
  const b = $("recalibrer"), debut = Date.now(), categorie = insp.categorie;
  b.disabled = true;
  const compteur = setInterval(() => { b.textContent = `Calcul, ${Math.round((Date.now() - debut) / 1000)} s`; }, 250);
  try {
    await appel("/calibrate", { categorie, source: "calibration", eclairage: insp.eclairage, niveau: force() });
    if (categorie === insp.categorie) await analyser();
  } catch (e) { montrerErreur(e.message); }
  clearInterval(compteur);
  b.disabled = false;
  b.textContent = "Adapter à cette lumière";
};
$("reinitialiser").onclick = async () => {
  try { await appel("/reinitialiser", { categorie: insp.categorie }); await analyser(); }
  catch (e) { montrerErreur(e.message); }
};

// ---------- image ----------

function placerRideau() {
  const x = +$("glisse").value;
  $("rideau").style.left = x + "%";
  $("calque-g").style.clipPath = `inset(0 ${100 - x}% 0 0)`;
  $("calque-d").style.clipPath = `inset(0 0 0 ${x}%)`;
}
$("glisse").oninput = placerRideau;
placerRideau();

$("voir-cartes").onchange = (e) => $("plateau").classList.toggle("sans-cartes", !e.target.checked);
$("voir-contour").onchange = afficherContour;
function afficherContour() {
  const defaut = insp.piece && insp.piece.label === 1, visible = defaut && $("voir-contour").checked;
  $("option-contour").hidden = !defaut;
  if (visible) $("contour").src = "/contour?chemin=" + encodeURIComponent(insp.piece.chemin);
  $("contour").hidden = !visible;
}

// ---------- choix de la piece ----------

function remplirPlanche() {
  const type = $("type").value;
  $("planche").replaceChildren(...insp.exemples.filter((x) => x.type === type).map((x) => {
    const b = document.createElement("button"), i = new Image();
    i.loading = "lazy";
    i.alt = `${NOMS_DEFAUT[x.type] || x.type}, ${x.chemin.split("/").pop()}`;
    i.src = `/image?taille=128&chemin=${encodeURIComponent(x.chemin)}`;
    b.append(i);
    b.dataset.chemin = x.chemin;
    b.onclick = () => choisirPiece(x);
    return b;
  }));
  $("planche").scrollLeft = 0;
}
function choisirPiece(x) {
  insp.piece = x; insp.fichier = null;
  $("fichier").value = "";
  for (const b of $("planche").children) b.setAttribute("aria-pressed", b.dataset.chemin === x.chemin);
  const b = [...$("planche").children].find((e) => e.dataset.chemin === x.chemin);
  if (b) $("planche").scrollLeft = b.offsetLeft - $("planche").offsetLeft - 200;
  $("piece").textContent = x.label ? `Pièce abîmée : ${(NOMS_DEFAUT[x.type] || x.type).toLowerCase()}` : "Pièce normale";
  afficherContour(); montrerLumieres(); analyser();
}
$("suite").onclick = () => $("planche").scrollBy({ left: 0.8 * $("planche").clientWidth, behavior: "smooth" });
$("type").onchange = () => {
  remplirPlanche();
  choisirPiece(insp.exemples.find((x) => x.type === $("type").value));
};
$("fichier").onchange = (e) => {
  if (!e.target.files.length) return;
  insp.fichier = e.target.files[0]; insp.piece = null;
  for (const b of $("planche").children) b.setAttribute("aria-pressed", false);
  $("piece").textContent = insp.fichier.name;
  afficherContour(); montrerLumieres(); analyser();
};

ouvertures.inspection = async () => {
  if (insp.categorie === etat.categorie) { changerLumiere(); return; }
  const categorie = insp.categorie = etat.categorie;
  insp.calibration = null;
  try {
    const liste = await appel("/exemples/" + categorie);
    if (categorie !== insp.categorie) return;
    if (!liste.length) throw new Error(`Aucune image de test pour ${categorie}. Vérifier le dossier data/MVTecAD.`);
    insp.exemples = liste;
    const types = [...new Set(liste.map((x) => x.type))].sort((a, b) => (b === "good") - (a === "good") || a.localeCompare(b));
    $("type").replaceChildren(...types.map((t) => new Option(NOMS_DEFAUT[t] || t, t)));
    remplirPlanche();
    choisirPiece(liste.find((x) => x.type === types[0]));
    changerLumiere();
  } catch (e) { montrerErreur(e.message); }
};
