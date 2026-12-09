"""Melatih, mengevaluasi, dan menyimpan model prediksi tingkat stres mahasiswa.
Alur sama dengan UTS: split stratified 80:20 -> IsolationForest (hanya data latih)
-> Pipeline(RobustScaler + Random Forest) -> GridSearchCV 5-fold -> evaluasi data uji."""
import json, joblib, warnings
import pandas as pd, numpy as np
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score)
warnings.filterwarnings("ignore")

FITUR = ["Study_Hours_Per_Day", "Extracurricular_Hours_Per_Day", "Sleep_Hours_Per_Day",
         "Social_Hours_Per_Day", "Physical_Activity_Hours_Per_Day", "GPA"]
KELAS = ["Low", "Moderate", "High"]

df = pd.read_csv("student_lifestyle_dataset.csv")
y = df["Stress_Level"].map({k: i for i, k in enumerate(KELAS)})
X = df[FITUR]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
mask = IsolationForest(contamination=0.01, random_state=42).fit(Xtr).predict(Xtr) == 1
Xtr, ytr = Xtr[mask], ytr[mask]

pipe = Pipeline([("scaler", RobustScaler()), ("model", RandomForestClassifier(random_state=42))])
grid = {"model__n_estimators": [100, 200, 300], "model__max_depth": [5, 10, None],
        "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 2]}
skf = StratifiedKFold(5, shuffle=True, random_state=42)
gs = GridSearchCV(pipe, grid, cv=skf, scoring="accuracy").fit(Xtr, ytr)
model = gs.best_estimator_

pred = model.predict(Xte)
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro")
metrik = {"cv_accuracy": round(gs.best_score_, 4), "test_accuracy": round(accuracy_score(yte, pred), 4),
          "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4),
          "auc_ovr": round(roc_auc_score(yte, model.predict_proba(Xte), multi_class="ovr"), 4),
          "best_params": {k: v for k, v in gs.best_params_.items()},
          "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
          "confusion_matrix": confusion_matrix(yte, pred).tolist(),
          "sklearn": sklearn.__version__}
ranges = {f_: (float(X[f_].min()), float(X[f_].max()), float(X[f_].median())) for f_ in FITUR}
imp = dict(zip(FITUR, model.named_steps["model"].feature_importances_.round(4).tolist()))
joblib.dump({"model": model, "features": FITUR, "classes": KELAS, "ranges": ranges,
             "metrics": metrik, "importance": imp}, "model_stres.joblib")
json.dump(metrik, open("metrik.json", "w"), indent=2)
print(json.dumps(metrik, indent=2)); print(imp)
