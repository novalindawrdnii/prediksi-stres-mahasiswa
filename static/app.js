"use strict";
const JAM = [
  {k: "belajar", n: "Belajar", c: "--c-belajar"}, {k: "tidur", n: "Tidur", c: "--c-tidur"},
  {k: "ekskul", n: "Ekstrakurikuler", c: "--c-ekskul"}, {k: "sosial", n: "Sosial", c: "--c-sosial"},
  {k: "fisik", n: "Aktivitas fisik", c: "--c-fisik"}];
const NAMA_KELAS = {Low: "Rendah", Moderate: "Sedang", High: "Tinggi"};
const $ = (id) => document.getElementById(id);
const CIRC = 2 * Math.PI * 80;
let timer = null, reqNo = 0;

function nilai() {
  const v = {};
  ["belajar", "tidur", "ekskul", "sosial", "ipk"].forEach((k) => (v[k] = parseFloat($(k).value)));
  v.fisik = Math.round((24 - (v.belajar + v.tidur + v.ekskul + v.sosial)) * 10) / 10;
  return v;
}
function gambarRing(v) {
  const g = $("ring-seg"); g.innerHTML = ""; let offset = 0;
  JAM.forEach((j) => {
    const jam = Math.max(0, v[j.k]), len = (jam / 24) * CIRC;
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", 100); c.setAttribute("cy", 100); c.setAttribute("r", 80);
    c.style.stroke = `var(${j.c})`;
    c.setAttribute("stroke-dasharray", `${len} ${CIRC - len}`);
    c.setAttribute("stroke-dashoffset", -offset);
    g.appendChild(c); offset += len;
  });
  $("legend").innerHTML = JAM.map((j) =>
    `<li style="--c:var(${j.c})"><i></i>${j.n}<span>${v[j.k].toFixed(1)} jam</span></li>`).join("");
}
function tampilLabel(v) {
  ["belajar", "tidur", "ekskul", "sosial", "fisik"].forEach((k) => ($("v-" + k).textContent = v[k].toFixed(1)));
  $("v-ipk").textContent = v.ipk.toFixed(2);
}
function tampilError(pesan) {
  $("error").hidden = !pesan; $("error").textContent = pesan || "";
  if (pesan) { $("hasil").hidden = true; $("kosong").hidden = true; }
}
const WARNA_KELAS = {Low: "#16a34a", Moderate: "#eab308", High: "#dc2626"};
function grafikProba(prob) {
  const X0 = 44, W = 340, Y0 = 20, H = 170, slot = W / 3, lebar = 64;
  let s = `<svg class="chart" viewBox="0 0 400 240" role="img" aria-label="Grafik batang probabilitas tiap kelas">`;
  [0, 25, 50, 75, 100].forEach((t) => {
    const y = Y0 + H - (t / 100) * H;
    s += `<line x1="${X0}" x2="${X0 + W}" y1="${y}" y2="${y}" class="grid"/>` +
         `<text x="${X0 - 8}" y="${y + 4}" text-anchor="end" class="tick">${t}%</text>`;
  });
  ["Low", "Moderate", "High"].forEach((k, i) => {
    const p = prob[k], h = Math.max(p * H, p > 0 ? 1 : 0), x = X0 + i * slot + (slot - lebar) / 2, y = Y0 + H - h;
    s += `<rect x="${x}" y="${y}" width="${lebar}" height="${h}" rx="3" fill="${WARNA_KELAS[k]}"/>` +
         `<text x="${x + lebar / 2}" y="${y - 6}" text-anchor="middle" class="val">${(p * 100).toFixed(1)}%</text>` +
         `<text x="${x + lebar / 2}" y="${Y0 + H + 22}" text-anchor="middle" class="cat">${NAMA_KELAS[k]} (${k})</text>`;
  });
  return s + "</svg>";
}
function tampilHasil(r) {
  $("kosong").hidden = true; $("hasil").hidden = false;
  const b = $("badge"); b.textContent = r.label; b.className = "badge " + r.kelas;
  $("yakin").textContent = `keyakinan ${(r.keyakinan * 100).toFixed(0)}%`;
  $("saran").textContent = r.saran;
  $("proba").innerHTML = grafikProba(r.probabilitas);
  $("warn").hidden = r.peringatan.length === 0; $("warn").textContent = r.peringatan.join(" ");
}
function isiTrek() {
  document.querySelectorAll("input[type=range]").forEach((e) => {
    e.style.setProperty("--p", ((e.value - e.min) / (e.max - e.min)) * 100 + "%");
  });
}
async function prediksi() {
  const v = nilai(), no = ++reqNo;
  const body = {belajar: v.belajar, tidur: v.tidur, ekskul: v.ekskul, sosial: v.sosial, ipk: v.ipk};
  try {
    const res = await fetch("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const data = await res.json();
    if (no !== reqNo) return;               // abaikan respons yang sudah usang
    if (!res.ok) { tampilError(data.error); return; }
    tampilError(""); tampilHasil(data);
  } catch (e) { tampilError("Tidak dapat menghubungi server. Pastikan aplikasi masih berjalan."); }
}
function perbarui() {
  isiTrek();
  const v = nilai(); tampilLabel(v); gambarRing(v);
  clearTimeout(timer); timer = setTimeout(prediksi, 300);
}
["belajar", "tidur", "ekskul", "sosial", "ipk"].forEach((k) => $(k).addEventListener("input", perbarui));
perbarui();
