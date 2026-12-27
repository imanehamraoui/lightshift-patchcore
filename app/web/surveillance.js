// Page Surveillance : l'API calcule la derive du flux, la page le rejoue piece par piece
const surv = { categorie: null, d: null, vues: 0, minuterie: null };
const N_IMAGES = 80, CADENCE = 120;       // ms entre deux pieces

for (const [cle, nom] of Object.entries(NOMS_ECLAIRAGE)) $("s-eclairage").add(new Option(nom, cle));
$("s-eclairage").value = "luminosite";

const adresse = (d, i) => `/image?taille=200&chemin=${encodeURIComponent(d.images[i])}`
  + (i >= d.changement ? `&eclairage=${d.eclairage}&niveau=${d.niveau}` : "");

function annoncer(titre, texte, classe = "") {
  $("s-etat").className = "etat-ligne " + classe;
  $("s-etat").querySelector("h2").textContent = titre;
  $("s-etat").querySelector("p").textContent = texte;
}

$("lancer").onclick = async () => {
  const b = $("lancer"), debut = Date.now(), categorie = etat.categorie;
  const changement = Math.min(65, Math.max(25, Math.round(+$("s-changement").value) || 40));
  $("s-changement").value = changement;
  arreter();
  b.disabled = true;
  annoncer("Lecture des pièces", `Le réseau lit ${N_IMAGES} pièces normales avant le départ de la ligne.`);
  const compteur = setInterval(() => { b.textContent = `Lecture, ${Math.round((Date.now() - debut) / 1000)} s`; }, 250);
  try {
    const d = await appel("/surveillance", {
      categorie, eclairage: $("s-eclairage").value, niveau: $("s-niveau").value, changement, n_images: N_IMAGES,
    });
    montrerErreur("");
    // toutes les images sont chargees avant le depart, pour un defilement regulier
    const images = await Promise.all(d.images.map((_, i) => new Promise((ok) => {
      const im = new Image(); im.alt = ""; im.onload = im.onerror = () => ok(im); im.src = adresse(d, i);
    })));
    if (categorie === etat.categorie) rejouer(d, images);
  } catch (e) { montrerErreur(e.message); arreter(); }
  clearInterval(compteur);
  b.disabled = false;
  b.textContent = "Lancer la ligne";
};

function arreter() {
  clearInterval(surv.minuterie);
  surv.d = null; surv.vues = 0;
  $("s-tranches").replaceChildren();
  $("s-image").hidden = true;
  reglerLampe($("s-scene"), "reference", 0);
  $("s-recalibrer").hidden = true;
  annoncer("Ligne à l'arrêt", "Des pièces normales vont passer, puis la lumière va changer. La dérive compare les 20 dernières images à celles de l'apprentissage.");
  tracer();
}

function rejouer(d, images) {
  surv.d = d; surv.vues = 0;
  annoncer("Lumière stable", "Les pièces passent sous la lumière d'origine.", "stable");
  surv.minuterie = setInterval(() => {
    if (surv.vues === d.changement) reglerLampe($("s-scene"), d.eclairage, d.niveau);
    $("s-image").src = images[surv.vues].src;
    $("s-image").hidden = false;
    $("s-tranches").append(images[surv.vues]);
    surv.vues += 1;
    tracer();
    if (d.image_alerte === surv.vues) {
      if (d.fausse_alerte) annoncer("Fausse alerte", `L'alerte se déclenche à la pièce ${d.image_alerte}, avant le changement de lumière.`, "change");
      else annoncer("Lumière changée", `Alerte à la pièce ${d.image_alerte}, ${d.delai} pièces après le changement. La limite de décision doit être réglée à nouveau.`, "change");
    }
    if (surv.vues === images.length) { clearInterval(surv.minuterie); conclure(d); }
  }, CADENCE);
}

function conclure(d) {
  if (d.fausse_alerte) return;
  if (d.avertissement) {
    annoncer("Alerte désactivée pour cette pièce", d.avertissement);
  } else if (d.seuil_alerte === null) {
    const avant = d.derive[d.image_fin_fenetre.indexOf(d.changement)], fin = d.derive[d.derive.length - 1];
    annoncer(`Dérive de ${nombre(avant)} à ${nombre(fin)}`, "Pas d'alerte automatique : son seuil n'est pas encore calculé (results/alerte/seuil_alerte.json).");
  } else if (d.image_alerte === null) {
    annoncer("Pas d'alerte", `Le changement (${condition(d.eclairage, d.niveau)}) est resté sous le seuil d'alerte.`, "stable");
  }
  $("s-recalibrer").hidden = false;
}

$("s-recalibrer").onclick = async () => {
  const b = $("s-recalibrer"), d = surv.d, debut = Date.now();
  b.disabled = true;
  const compteur = setInterval(() => { b.textContent = `Calcul, ${Math.round((Date.now() - debut) / 1000)} s`; }, 250);
  try {
    await appel("/calibrate", { categorie: d.categorie, source: "calibration", eclairage: d.eclairage, niveau: d.niveau });
    // on revient a l'inspection, sous la lumiere qui vient d'etre recalibree
    insp.eclairage = d.eclairage; insp.niveau = d.niveau;
    location.hash = "inspection";
  } catch (e) { montrerErreur(e.message); }
  clearInterval(compteur);
  b.disabled = false;
  b.textContent = "Adapter à cette lumière";
};

function tracer() {
  const svg = $("s-courbe"), d = surv.d, L = svg.clientWidth, H = svg.clientHeight;
  if (!L) return;
  svg.setAttribute("viewBox", `0 0 ${L} ${H}`);
  // la piece i occupe la colonne i-1 : la courbe tombe juste au-dessus de sa tranche
  const G = 56, haut = 26, bas = H - 26, max = d ? 1.1 * Math.max(...d.derive, d.seuil_alerte || 0) : 1;
  const x = (i) => G + ((L - G) * (i - 0.5)) / N_IMAGES, y = (v) => bas - ((bas - haut) * v) / max;
  let s = `<line x1="${G}" y1="${bas}" x2="${L}" y2="${bas}" stroke="#8791a8"/><text x="0" y="14">Dérive</text>`;
  for (const i of [1, 20, 40, 60, 80]) s += `<text x="${x(i)}" y="${H - 7}" text-anchor="middle">${i}</text>`;
  if (d) {
    for (const f of [0.5, 1]) s += `<line x1="${G}" y1="${y((max / 1.1) * f)}" x2="${L}" y2="${y((max / 1.1) * f)}" stroke="#dfe3ec"/><text x="${G - 10}" y="${y((max / 1.1) * f) + 5}" text-anchor="end">${nombre((max / 1.1) * f)}</text>`;
    if (surv.vues > d.changement) {
      const c = x(d.changement + 0.5);
      s += `<line x1="${c}" y1="${haut - 6}" x2="${c}" y2="${bas}" stroke="#1f3763" stroke-width="2"/><text x="${c + 9}" y="${haut + 6}">La lumière change</text>`;
    }
    if (d.seuil_alerte !== null) s += `<line x1="${G}" y1="${y(d.seuil_alerte)}" x2="${L}" y2="${y(d.seuil_alerte)}" stroke="#d3222e" stroke-width="2"/><text x="${G + 6}" y="${y(d.seuil_alerte) - 8}">Seuil d'alerte</text>`;
    const points = d.derive.map((v, k) => [d.image_fin_fenetre[k], v]).filter(([i]) => i <= surv.vues);
    if (points.length) {
      const [i, v] = points[points.length - 1];
      s += `<polyline points="${points.map(([a, b]) => `${x(a)},${y(b)}`).join(" ")}" fill="none" stroke="#1f3763" stroke-width="4" stroke-linejoin="round"/>`
        + `<circle cx="${x(i)}" cy="${y(v)}" r="8" fill="#1f3763"/>`;
    }
    if (d.image_alerte !== null && surv.vues >= d.image_alerte) {
      s += `<circle cx="${x(d.image_alerte)}" cy="${y(d.derive[d.image_fin_fenetre.indexOf(d.image_alerte)])}" r="12" fill="#fff" stroke="#d3222e" stroke-width="5"/>`;
    }
  }
  svg.innerHTML = s;
}
addEventListener("resize", tracer);

ouvertures.surveillance = () => {
  if (surv.categorie !== etat.categorie) { surv.categorie = etat.categorie; arreter(); } else tracer();
};
