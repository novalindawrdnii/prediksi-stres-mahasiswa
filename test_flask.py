"""Pengujian API Flask memakai test client (tanpa menjalankan server)."""
import json, time
import pandas as pd
from app import app

c = app.test_client(); hasil = []
def catat(no, kasus, harapan, aktual, ok):
    hasil.append({"no": no, "kasus": kasus, "harapan": harapan, "aktual": aktual, "status": "Lulus" if ok else "GAGAL"})
    print(no, kasus, "->", aktual, "|", "Lulus" if ok else "GAGAL")
def post(d): return c.post("/api/predict", json=d)
ok_in = {"belajar": 7.5, "tidur": 7.5, "ekskul": 2, "sosial": 2.7, "ipk": 3.1}

r = c.get("/health"); catat(1, "GET /health", "200 dan status ok", f"{r.status_code} {r.json}", r.status_code == 200 and r.json["status"] == "ok")
r = c.get("/"); catat(2, "GET / (halaman web)", "200 dan HTML", f"{r.status_code}, {len(r.data)} byte", r.status_code == 200 and b"Jam 24 Mahasiswa" in r.data)
r = post(ok_in); j = r.json
catat(3, "Prediksi nilai bawaan", "200, kelas valid, probabilitas berjumlah 1", f"{r.status_code} {j['kelas']} sum={sum(j["probabilitas"].values()):.4f}",
      r.status_code == 200 and j["kelas"] in ("Low", "Moderate", "High") and abs(sum(j["probabilitas"].values()) - 1) < 1e-3)
catat(4, "Respons memuat skenario what-if", "Ada 4 skenario", f"{len(j['skenario'])} skenario", len(j["skenario"]) == 4)
r = post({**ok_in, "belajar": 10, "tidur": 10, "ekskul": 4, "sosial": 6}); catat(5, "Total jam > 24", "400 + pesan error", f"{r.status_code} {r.json.get('error','')[:45]}", r.status_code == 400)
r = post({"belajar": 5, "tidur": 5, "ekskul": 0, "sosial": 0, "ipk": 3.1}); catat(6, "Aktivitas fisik hasil hitung 14 jam (>13)", "400 + pesan error", f"{r.status_code} {r.json.get('error','')[:45]}", r.status_code == 400)
r = post({k: v for k, v in ok_in.items() if k != "ipk"}); catat(7, "Kolom ipk hilang", "400", f"{r.status_code} {r.json.get('error','')}", r.status_code == 400)
r = post({**ok_in, "tidur": "banyak"}); catat(8, "Nilai bukan angka", "400", f"{r.status_code} {r.json.get('error','')}", r.status_code == 400)
r = post({**ok_in, "ipk": 4.5}); catat(9, "IPK di luar rentang (4,5)", "400", f"{r.status_code} {r.json.get('error','')}", r.status_code == 400)
r = c.post("/api/predict", data="bukan json", content_type="text/plain"); catat(10, "Body bukan JSON", "400", str(r.status_code), r.status_code == 400)
r = post({**ok_in, "ipk": 2.0}); catat(11, "IPK 2,0 (di bawah rentang latih)", "200 dengan peringatan", f"{r.status_code}, peringatan={len(r.json['peringatan'])}", r.status_code == 200 and len(r.json["peringatan"]) == 1)
l1 = post({"belajar": 9.5, "tidur": 5.5, "ekskul": 1, "sosial": 1.5, "ipk": 3.8}).json["kelas"]
l2 = post({"belajar": 5.2, "tidur": 9, "ekskul": 2, "sosial": 3.5, "ipk": 2.6}).json["kelas"]
catat(12, "Belajar 9,5 / tidur 5,5 / IPK 3,8 dan Belajar 5,2 / tidur 9 / IPK 2,6", "High dan Low", f"{l1} dan {l2}", l1 == "High" and l2 == "Low")
df = pd.read_csv("student_lifestyle_dataset.csv"); ok = tot = 0; t0 = time.time()
for k in ["Low", "Moderate", "High"]:
    for _, x in df[df.Stress_Level == k].sample(100, random_state=1).iterrows():
        j = post({"belajar": x.Study_Hours_Per_Day, "tidur": x.Sleep_Hours_Per_Day, "ekskul": x.Extracurricular_Hours_Per_Day,
                  "sosial": x.Social_Hours_Per_Day, "ipk": x.GPA}).json
        tot += 1; ok += j.get("kelas") == k
catat(13, "300 baris asli dataset (100 per kelas) melalui API", "Prediksi sama dengan label", f"{ok}/{tot} benar", ok == tot)
r = c.get("/api/model-info"); j = r.json
catat(14, "GET /api/model-info", "Metrik, confusion matrix 3x3, importance", f"{r.status_code}, acc={j['metrik']['test_accuracy']}, cm={len(j['confusion_matrix'])}x{len(j['confusion_matrix'][0])}",
      r.status_code == 200 and len(j["confusion_matrix"]) == 3 and len(j["importance"]) == 6)
json.dump(hasil, open("hasil_uji_flask.json", "w"), indent=1, ensure_ascii=False)
print("Lulus %d/%d" % (sum(h["status"] == "Lulus" for h in hasil), len(hasil)))
