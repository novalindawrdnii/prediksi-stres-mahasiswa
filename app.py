"""Aplikasi web Flask: prediksi tingkat stres mahasiswa (Low / Moderate / High)."""
import os
import subprocess
import sys
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

MODEL_FILE = os.path.join(BASE, "model_stres.joblib")
if not os.path.exists(MODEL_FILE):  # server baru: latih model dulu (sekitar 1 menit)
    subprocess.run([sys.executable, "train_model.py"], cwd=BASE, check=True)
PAKET = joblib.load(MODEL_FILE)
MODEL, FITUR, KELAS = PAKET["model"], PAKET["features"], PAKET["classes"]
RNG = PAKET["ranges"]
TOTAL_JAM = 24.0

# nama kolom masukan API -> nama kolom model
MASUKAN = {"belajar": "Study_Hours_Per_Day", "ekskul": "Extracurricular_Hours_Per_Day",
           "tidur": "Sleep_Hours_Per_Day", "sosial": "Social_Hours_Per_Day", "ipk": "GPA"}
BATAS = {"belajar": (5, 10), "ekskul": (0, 4), "tidur": (5, 10), "sosial": (0, 6), "ipk": (2.0, 4.0)}
LABEL_ID = {"Low": "Rendah", "Moderate": "Sedang", "High": "Tinggi"}
SARAN = {
    "Low": "Pola harian tergolong seimbang. Pertahankan kebiasaan tidur dan aktivitas yang sudah baik.",
    "Moderate": "Ada tanda tekanan yang perlu diperhatikan. Atur ulang waktu belajar dan pastikan tidur cukup.",
    "High": "Pola harian menunjukkan beban yang tinggi. Pertimbangkan mengurangi jam belajar, menambah tidur, "
            "dan berbicara dengan teman atau konselor kampus.",
}


class InputError(ValueError):
    pass


def baca_input(data):
    """Validasi masukan JSON dan hitung jam aktivitas fisik dari sisa 24 jam."""
    if not isinstance(data, dict):
        raise InputError("Body harus berupa JSON object.")
    nilai = {}
    for k, (lo, hi) in BATAS.items():
        if k not in data:
            raise InputError(f"Kolom '{k}' wajib diisi.")
        v = data[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise InputError(f"Kolom '{k}' harus berupa angka.")
        if not (lo <= v <= hi):
            raise InputError(f"Kolom '{k}' harus di antara {lo} dan {hi}.")
        nilai[k] = float(v)
    fisik = round(TOTAL_JAM - (nilai["belajar"] + nilai["tidur"] + nilai["ekskul"] + nilai["sosial"]), 1)
    lo, hi = RNG["Physical_Activity_Hours_Per_Day"][0], RNG["Physical_Activity_Hours_Per_Day"][1]
    if fisik < lo:
        raise InputError(f"Total jam belajar, tidur, ekstrakurikuler, dan sosial melebihi 24 jam "
                         f"(kelebihan {abs(fisik):.1f} jam).")
    if fisik > hi:
        raise InputError(f"Aktivitas fisik hasil hitung {fisik:.1f} jam melebihi batas data latih ({hi:.0f} jam). "
                         "Tambah jam pada kegiatan lain.")
    nilai["fisik"] = fisik
    return nilai


def prediksi(n):
    x = pd.DataFrame([[n["belajar"], n["ekskul"], n["tidur"], n["sosial"], n["fisik"], n["ipk"]]], columns=FITUR)
    proba = MODEL.predict_proba(x)[0]
    idx = int(proba.argmax())
    return {"kelas": KELAS[idx], "label": LABEL_ID[KELAS[idx]], "keyakinan": round(float(proba[idx]), 4),
            "probabilitas": {k: round(float(p), 4) for k, p in zip(KELAS, proba)}}


def skenario(n):
    """Skenario what-if: geser 1 jam antara satu kegiatan dan aktivitas fisik (total tetap 24 jam)."""
    daftar = [("Tidur +1 jam", "tidur", 1), ("Tidur −1 jam", "tidur", -1),
              ("Belajar −1 jam", "belajar", -1), ("Belajar +1 jam", "belajar", 1)]
    hasil = []
    for nama, kunci, d in daftar:
        n2 = dict(n)
        n2[kunci] = round(n2[kunci] + d, 1)
        try:
            n2 = baca_input({k: n2[k] for k in BATAS})
        except InputError:
            continue
        p = prediksi(n2)
        hasil.append({"nama": nama, "kelas": p["kelas"], "label": p["label"], "keyakinan": p["keyakinan"]})
    return hasil


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", model="RandomForest", n_fitur=len(FITUR))


@app.post("/api/predict")
def api_predict():
    try:
        n = baca_input(request.get_json(silent=True))
    except InputError as e:
        return jsonify(error=str(e)), 400
    hasil = prediksi(n)
    hasil["saran"] = SARAN[hasil["kelas"]]
    hasil["fisik"] = n["fisik"]
    hasil["skenario"] = skenario(n)
    peringatan = []
    if n["ipk"] < RNG["GPA"][0]:
        peringatan.append(f"IPK di bawah rentang data latih ({RNG['GPA'][0]}). Hasil kurang andal.")
    hasil["peringatan"] = peringatan
    return jsonify(hasil)


@app.get("/api/model-info")
def api_model_info():
    m = PAKET["metrics"]
    return jsonify(metrik={k: m[k] for k in ["cv_accuracy", "test_accuracy", "precision_macro", "recall_macro",
                                             "f1_macro", "auc_ovr", "n_train", "n_test"]},
                   confusion_matrix=m["confusion_matrix"], kelas=KELAS,
                   importance=PAKET["importance"], best_params=m["best_params"])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
