"""
Empirická analýza detekce praní špinavých peněz na reálném datasetu PaySim.
=============================================================================

CO TENTO SKRIPT DĚLÁ (odpovídá metodice popsané v kapitole 4 diplomové práce):
  1. Načte reálný transakční dataset PaySim (CSV).
  2. Provede feature engineering (errorBalanceOrig, errorBalanceDest,
     amount_to_oldbalanceOrg_ratio, origBalanceDepleted, isMerchantDest,
     one-hot encoding proměnné 'type').
  3. Rozdělí data na trénikovou (75 %) a testovací (25 %) množinu,
     stratifikovaně podle isFraud.
  4. Na tréninkové množině aplikuje SMOTE (vyvážení tříd na poměr 50:50).
     Testovací množina zůstává neupravená (odpovídá reálným podmínkám).
  5. Natrénuje tři klasifikační modely:
       - logistická regrese
       - Random Forest (n_estimators=200, max_depth=12, class_weight='balanced')
       - XGBoost (n_estimators=200, max_depth=6, learning_rate=0.1)
  6. Spočítá evaluační metriky (precision, recall, F1, ROC-AUC, PR-AUC),
     matice záměn a důležitost proměnných u XGBoost.
  7. Uloží grafy (obrázky 1-7 z kapitoly 5) a souhrnný JSON se všemi čísly
     do složky ./outputs, aby šly snadno zkopírovat zpět do textu práce.

JAK ZÍSKAT DATA (soubor se kvůli velikosti a licenci nedá stáhnout automaticky):
  1. Jdi na https://www.kaggle.com/datasets/ealaxi/paysim1
     (dataset "Synthetic Financial Datasets For Fraud Detection", autoři
     Lopez-Rojas, Elmir a Axelsson - to je přesně simulátor PaySim citovaný
     v teoretické části práce).
  2. Stáhni soubor PS_20174392719_1491204439457_log.csv (cca 470 MB, potřebuješ
     zdarma Kaggle účet).
  3. Ulož ho do stejné složky jako tento skript a přejmenuj na "paysim.csv",
     NEBO uprav proměnnou DATA_PATH níže na skutečnou cestu k souboru.

JAK SPUSTIT VE VISUAL STUDIO CODE:
  1. Nainstaluj Python (python.org, verze 3.10+) a rozšíření "Python" ve VS Code.
  2. Otevři složku s tímto skriptem a souborem dat ve VS Code.
  3. Otevři terminál ve VS Code (Terminal -> New Terminal) a spusť:

       python -m venv venv
       venv\\Scripts\\activate        (Windows)
       source venv/bin/activate       (Mac/Linux)

       pip install pandas numpy scikit-learn xgboost matplotlib seaborn imbalanced-learn

  4. Spusť skript:

       python aml_analysis.py

  5. Běh může trvat cca 10-25 minut a spotřebovat několik GB RAM (dataset má
     6,36 milionu řádků). Pokud tvůj počítač nestíhá / dochází paměť, nastav
     SUBSAMPLE = True níže - použije se náhodný, ale reprezentativní
     podvzorek dat (výsledky budou mírně méně přesné, ale postup zůstává
     validní a musíš to jen v práci zmínit jako drobnou úpravu metodiky).

DŮLEŽITÉ - PŘED OPĚTOVNÝM SPUŠTĚNÍM (kontrola reprodukovatelnosti):
  Pokud jsi tento skript už jednou spustil a máš soubor outputs/results_summary.json
  z minula, PŘEJMENUJ si ho nejdřív na results_summary_PREVIOUS_BACKUP.json
  (ve stejné složce outputs/). Skript pak na konci automaticky porovná nové
  výsledky se starými a napíše ti, jestli si přesně odpovídají (měly by,
  díky pevně nastavenému random_state=42 - viz komentář níže).

CO SKRIPT NOVĚ UKLÁDÁ (kvůli požadavku vedoucího práce na ověřitelnost):
  Po natrénování se každý model uloží jako samostatný soubor do outputs/:
    - model_logisticka_regrese.joblib (+ scaler_logisticka_regrese.joblib)
    - model_random_forest.joblib
    - model_xgboost.joblib
  Tyto soubory, spolu s tímto skriptem, nahraj na GitHub (nebo jiné veřejně
  dostupné úložiště) a odkaz pošli zpět - vložíme ho do práce jako přílohu,
  aby si vedoucí/oponent mohl modely sám ověřit bez nutnosti je přetrénovávat.

CO MI POSLAT ZPĚT:
  - Celý obsah souboru outputs/results_summary.json (tam jsou přesně ta čísla,
    která potřebuji přepsat do tabulek 2 a 3 a do textu kapitoly 5 a 6) -
    i kdyby byl identický s tím, co už mám, pošli ho pro jistotu znovu.
  - Odkaz na GitHub (nebo jiné úložiště) s nahranými soubory model_*.joblib,
    tímto skriptem a daty (nebo alespoň odkazem na stažení dat z Kaggle).
"""

import os
import json
import time

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# ----------------------------------------------------------------------
# NASTAVENÍ - uprav podle potřeby
# ----------------------------------------------------------------------
DATA_PATH = "paysim.csv"     # cesta ke staženému CSV
OUTDIR = "outputs"
RANDOM_STATE = 42
SUBSAMPLE = False             # nastav na True, pokud dojde paměť/čas
SUBSAMPLE_LEGIT_N = 800_000   # kolik legitimních transakcí ponechat, když SUBSAMPLE=True

os.makedirs(OUTDIR, exist_ok=True)
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})

t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:6.1f}s] {msg}")


# ----------------------------------------------------------------------
# 1) Načtení dat
# ----------------------------------------------------------------------
log("Načítám data...")
dtype_map = {
    "step": "int32", "type": "category", "amount": "float32",
    "nameOrig": "str", "oldbalanceOrg": "float32", "newbalanceOrig": "float32",
    "nameDest": "str", "oldbalanceDest": "float32", "newbalanceDest": "float32",
    "isFraud": "int8", "isFlaggedFraud": "int8",
}
df = pd.read_csv(DATA_PATH, dtype=dtype_map)
log(f"Načteno {df.shape[0]:,} řádků, {df.shape[1]} sloupců")

if SUBSAMPLE:
    log("SUBSAMPLE=True -> zmenšuji dataset (ponechávám všechny podvodné transakce)")
    fraud_df = df[df["isFraud"] == 1]
    legit_df = df[df["isFraud"] == 0].sample(
        n=min(SUBSAMPLE_LEGIT_N, (df["isFraud"] == 0).sum()), random_state=RANDOM_STATE
    )
    df = pd.concat([fraud_df, legit_df]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    log(f"Po subsamplingu: {df.shape[0]:,} řádků")

# ----------------------------------------------------------------------
# 2) EDA čísla pro kapitolu 5.1 (uložit než se pustíme do modelování)
# ----------------------------------------------------------------------
log("Počítám EDA statistiky...")
eda = {}
eda["n_total"] = int(len(df))
eda["n_fraud"] = int(df["isFraud"].sum())
eda["fraud_rate_pct"] = round(100 * eda["n_fraud"] / eda["n_total"], 4)

type_counts = df["type"].value_counts()
eda["type_counts"] = {k: int(v) for k, v in type_counts.items()}

fraud_by_type = df.groupby("type", observed=True)["isFraud"].agg(["sum", "count"])
fraud_by_type["pct"] = 100 * fraud_by_type["sum"] / fraud_by_type["count"]
eda["fraud_by_type"] = {
    idx: {"n_fraud": int(row["sum"]), "n_total": int(row["count"]), "pct": round(row["pct"], 4)}
    for idx, row in fraud_by_type.iterrows()
}

amount_stats = df.groupby("isFraud")["amount"].agg(["mean", "median", "std"])
eda["amount_stats"] = {
    ("legit" if k == 0 else "fraud"): {kk: round(float(vv), 2) for kk, vv in v.items()}
    for k, v in amount_stats.iterrows()
}

# Graf 1: počet transakcí podle typu
plt.figure(figsize=(7, 4.5))
type_counts.plot(kind="bar", color="#1c3d5a")
plt.title("Počet transakcí podle typu")
plt.ylabel("Počet transakcí")
plt.xlabel("Typ transakce")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek1_pocet_transakci_podle_typu.png")
plt.close()

# Graf 2: podíl podvodných transakcí podle typu
plt.figure(figsize=(7, 4.5))
fraud_by_type["pct"].plot(kind="bar", color="#c0392b")
plt.title("Podíl podvodných transakcí podle typu transakce")
plt.ylabel("Podíl podvodných transakcí (%)")
plt.xlabel("Typ transakce")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek2_podil_podvodnych_podle_typu.png")
plt.close()

# Graf 3: rozložení výše transakce (log) - legit vs fraud
plt.figure(figsize=(7, 4.5))
for label, sub in df.groupby("isFraud"):
    name = "Podvodné" if label == 1 else "Legitimní"
    sns.kdeplot(np.log1p(sub["amount"]), label=name)
plt.title("Rozložení výše transakce (log měřítko)")
plt.xlabel("log(1 + amount)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek3_rozlozeni_vyse_transakce.png")
plt.close()

log("EDA hotová, grafy 1-3 uloženy.")

# ----------------------------------------------------------------------
# 3) Feature engineering
# ----------------------------------------------------------------------
log("Feature engineering...")
df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
df["amount_to_oldbalanceOrg_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
df["origBalanceDepleted"] = (df["newbalanceOrig"] == 0).astype(int)
df["isMerchantDest"] = df["nameDest"].str.startswith("M").astype(int)

type_dummies = pd.get_dummies(df["type"], prefix="type")
feature_cols = [
    "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "errorBalanceOrig", "errorBalanceDest", "amount_to_oldbalanceOrg_ratio",
    "origBalanceDepleted", "isMerchantDest",
]
X = pd.concat([df[feature_cols], type_dummies], axis=1)
y = df["isFraud"].astype(int)
feature_names = list(X.columns)
log(f"Matice příznaků: {X.shape}, sloupce: {feature_names}")

# ----------------------------------------------------------------------
# 4) Train/test split (stratifikovaný 75:25)
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)
log(f"Trén: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,} "
    f"(podvodných v testu: {int(y_test.sum())})")

split_info = {
    "n_train": int(X_train.shape[0]),
    "n_test": int(X_test.shape[0]),
    "n_fraud_test": int(y_test.sum()),
}

# ----------------------------------------------------------------------
# 5) SMOTE na tréninkové množině
# ----------------------------------------------------------------------
log("Aplikuji SMOTE na tréninkovou množinu...")
smote = SMOTE(random_state=RANDOM_STATE)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
log(f"Po SMOTE: {X_train_sm.shape[0]:,} řádků, podíl tříd: "
    f"{y_train_sm.value_counts(normalize=True).to_dict()}")
split_info["n_train_after_smote"] = int(X_train_sm.shape[0])

# ----------------------------------------------------------------------
# 6) Trénování modelů
# ----------------------------------------------------------------------
results = {}
roc_data = {}
pr_data = {}
conf_matrices = {}


def evaluate(name, y_true, y_pred, y_proba):
    results[name] = {
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
    }
    cm = confusion_matrix(y_true, y_pred)
    conf_matrices[name] = cm.tolist()
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_data[name] = (fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    pr_data[name] = (prec, rec)
    log(f"{name}: precision={results[name]['precision']} recall={results[name]['recall']} "
        f"f1={results[name]['f1']} roc_auc={results[name]['roc_auc']} pr_auc={results[name]['pr_auc']}")


# --- Logistická regrese ---
log("Trénuji logistickou regresi...")
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc = scaler.transform(X_test)
logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
logreg.fit(X_train_sc, y_train_sm)
proba = logreg.predict_proba(X_test_sc)[:, 1]
pred = logreg.predict(X_test_sc)
evaluate("Logistická regrese", y_test, pred, proba)
joblib.dump(logreg, f"{OUTDIR}/model_logisticka_regrese.joblib")
joblib.dump(scaler, f"{OUTDIR}/scaler_logisticka_regrese.joblib")
log("Model uložen: outputs/model_logisticka_regrese.joblib")

# --- Random Forest ---
log("Trénuji Random Forest (může trvat několik minut)...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=12, class_weight="balanced",
    random_state=RANDOM_STATE, n_jobs=-1,
)
rf.fit(X_train_sm, y_train_sm)
proba = rf.predict_proba(X_test)[:, 1]
pred = rf.predict(X_test)
evaluate("Random Forest", y_test, pred, proba)
joblib.dump(rf, f"{OUTDIR}/model_random_forest.joblib")
log("Model uložen: outputs/model_random_forest.joblib")

# --- XGBoost ---
log("Trénuji XGBoost...")
xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
)
xgb_model.fit(X_train_sm, y_train_sm)
proba = xgb_model.predict_proba(X_test)[:, 1]
pred = xgb_model.predict(X_test)
evaluate("XGBoost", y_test, pred, proba)
joblib.dump(xgb_model, f"{OUTDIR}/model_xgboost.joblib")
log("Model uložen: outputs/model_xgboost.joblib")

feature_importance = dict(zip(feature_names, [round(float(v), 4) for v in xgb_model.feature_importances_]))

# ----------------------------------------------------------------------
# 7) Grafy výsledků
# ----------------------------------------------------------------------
log("Kreslím grafy výsledků...")

# Obrázek 4: ROC křivky
plt.figure(figsize=(6, 5.5))
for name, (fpr, tpr) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC křivky pro jednotlivé modely")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek4_roc_krivky.png")
plt.close()

# Obrázek 5: Precision-Recall křivky
plt.figure(figsize=(6, 5.5))
for name, (prec, rec) in pr_data.items():
    plt.plot(rec, prec, label=f"{name} (PR-AUC={results[name]['pr_auc']})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall křivky pro jednotlivé modely")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek5_pr_krivky.png")
plt.close()

# Obrázek 6: matice záměn - XGBoost
cm = np.array(conf_matrices["XGBoost"])
plt.figure(figsize=(5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Legitimní", "Podvodná"], yticklabels=["Legitimní", "Podvodná"])
plt.xlabel("Predikce modelu")
plt.ylabel("Skutečnost")
plt.title("Matice záměn - model XGBoost")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek6_matice_zamen_xgb.png")
plt.close()

# Obrázek 7: důležitost proměnných (top 10)
top10 = dict(sorted(feature_importance.items(), key=lambda x: -x[1])[:10])
plt.figure(figsize=(7, 4.5))
plt.barh(list(top10.keys())[::-1], list(top10.values())[::-1], color="#1c3d5a")
plt.title("Důležitost proměnných - model XGBoost (10 nejdůležitějších)")
plt.xlabel("Důležitost (gain)")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/obrazek7_dulezitost_promennych.png")
plt.close()

log("Grafy 4-7 uloženy.")

# ----------------------------------------------------------------------
# 8) Uložení souhrnného JSON se všemi čísly pro text práce
# ----------------------------------------------------------------------
summary = {
    "eda": eda,
    "split_info": split_info,
    "model_results": results,
    "confusion_matrices": conf_matrices,
    "feature_importance_top10": top10,
    "subsampled": SUBSAMPLE,
}
# Pokud existuje předchozí results_summary.json (ze zálohy), porovnáme nové
# výsledky se starými, aby bylo hned vidět, že sedí (kontrola reprodukovatelnosti).
old_path = f"{OUTDIR}/results_summary_PREVIOUS_BACKUP.json"
if os.path.exists(old_path):
    with open(old_path, encoding="utf-8") as f:
        old_summary = json.load(f)
    log("Porovnávám nové výsledky se starým results_summary_PREVIOUS_BACKUP.json...")
    all_match = True
    for model_name, new_metrics in results.items():
        old_metrics = old_summary.get("model_results", {}).get(model_name, {})
        for metric, new_val in new_metrics.items():
            old_val = old_metrics.get(metric)
            if old_val is None or abs(old_val - new_val) > 0.001:
                all_match = False
                log(f"  ROZDÍL! {model_name} / {metric}: staré={old_val} nové={new_val}")
    if all_match:
        log("  Shoda potvrzena – nové výsledky odpovídají starým (odchylka < 0.001).")
    else:
        log("  POZOR: některé hodnoty se liší o více než 0.001 - zkontroluj ručně.")

with open(f"{OUTDIR}/results_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

log(f"HOTOVO. Všechny výsledky jsou v {OUTDIR}/results_summary.json a grafy v {OUTDIR}/*.png")
log(f"Natrénované modely jsou uloženy jako outputs/model_*.joblib")
log(f"Celkový čas běhu: {time.time()-t0:.1f}s")
