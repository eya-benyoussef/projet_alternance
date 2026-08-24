import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import numpy as np

# 1. CHARGEMENT
df = pd.read_excel("terrasses-autorisations.xlsx")
print(f"Lignes brutes : {len(df)}")

# 2. NETTOYAGE
df = df.dropna(subset=["Typologie", "Arrondissement", "Longueur", "Largeur"]).copy()
df["Arrondissement"] = df["Arrondissement"].replace(75116, 75016)
df["arr_num"] = df["Arrondissement"].astype(int) % 100
df = df[(df["arr_num"] >= 1) & (df["arr_num"] <= 20)]
print(f"Lignes exploitables : {len(df)}")
df["surface"] = df["Longueur"] * df["Largeur"]

n_avant = len(df)
df = df[(df["surface"] > 0) & (df["surface"] < 200)]
print(f"Lignes retirees comme aberrantes (surface<=0 ou >200m2) : {n_avant - len(df)}")
print(f"Lignes exploitables : {len(df)}")

def group_typo(t: str) -> str:
    t = t.upper()
    if "ETALAGE" in t or "ÉTALAGE" in t:
        return "Etalage"
    if "COMMERCE ACCESSOIRE" in t:
        return "Commerce accessoire"
    if "FERM" in t:
        return "Terrasse fermee"
    if "CONTRE" in t:
        return "Contre-terrasse"
    if "TERRASSE" in t:
        return "Terrasse ouverte"
    return "Autre"

df["typo_grp"] = df["Typologie"].apply(group_typo)

ARRONDISSEMENTS_TOURISTIQUES = [1, 4, 5, 6, 7, 8, 18]
df["touristique"] = df["arr_num"].isin(ARRONDISSEMENTS_TOURISTIQUES)


# 4. STATISTIQUES DESCRIPTIVES
print("\nSurface moyenne par statut touristique ")
print(df.groupby("touristique")["surface"].agg(["count", "mean", "median"]))

print("\nSurface moyenne par type d'installation ")
print(df.groupby("typo_grp")["surface"].agg(["count", "mean"]))

# 5. MODELISATION : effet naif vs effet controle
print("\nModele naif : surface ~ touristique ")
m0 = smf.ols("surface ~ touristique", data=df).fit()
print(m0.summary().tables[1])
print(f"R2 = {m0.rsquared:.4f}")

print("\nModele controle : surface ~ touristique + type d'installation ")
m1 = smf.ols("surface ~ touristique + C(typo_grp)", data=df).fit()
print(m1.summary().tables[1])
print(f"R2 = {m1.rsquared:.4f}")

df.to_excel("terrasses_nettoye.xlsx", index=False)