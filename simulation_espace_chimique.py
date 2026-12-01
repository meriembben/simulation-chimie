"""
Simulation pédagogique : explorer l'espace chimique au hasard vs avec l'IA.

Lancer :  pip install streamlit numpy matplotlib
          streamlit run simulation_espace_chimique.py

Modèle simplifié : chaque point = une molécule (2 descripteurs fictifs).
Une "activité" cachée mesure son efficacité contre la cible (la serrure).
- Criblage aléatoire : on teste des molécules au hasard.
- Criblage guidé par IA : un modèle apprend des tests passés et choisit
  les prochaines molécules à tester (boucle itérative, diapo 13).
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="IA et espace chimique", layout="wide")
st.title("Explorer l'espace chimique : hasard vs IA")
st.caption("Simulation simplifiée (illustration, pas de vraie chimie).")

# ---------- Paramètres ----------
with st.sidebar:
    n_mol = st.slider("Molécules dans l'espace", 2000, 20000, 8000, 1000)
    budget = st.slider("Budget de tests (labo)", 50, 600, 200, 25)
    batch = st.slider("Molécules testées par cycle (IA)", 5, 50, 20, 5)
    explo = st.slider("Exploration de l'IA", 0.0, 1.0, 0.3, 0.05,
                      help="0 = exploite seulement ; 1 = explore beaucoup")
    seed = st.number_input("Graine aléatoire", 0, 9999, 42)
    go = st.button("Lancer la simulation", type="primary")


# ---------- Espace chimique fictif ----------
def creer_espace(n, rng):
    X = rng.uniform(0, 1, size=(n, 2))
    centres = rng.uniform(0.15, 0.85, size=(3, 2))   # zones actives
    hauteurs = np.array([1.0, 0.8, 0.6])
    act = np.zeros(n)
    for c, h in zip(centres, hauteurs):
        act += h * np.exp(-np.sum((X - c) ** 2, axis=1) / (2 * 0.08 ** 2))
    act += rng.normal(0, 0.03, n)                    # bruit expérimental
    return X, act


def modele(X, tested, y, explo):
    """Prédiction par noyau gaussien + bonus pour les zones peu explorées."""
    d = np.linalg.norm(X[:, None, :] - X[tested][None, :, :], axis=2)
    w = np.exp(-(d ** 2) / (2 * 0.06 ** 2)) + 1e-12
    pred = (w * y[None, :]).sum(1) / w.sum(1)
    incertitude = d.min(axis=1)                      # loin des tests = inconnu
    return pred + explo * incertitude * 2


def cribler_hasard(act, budget, rng):
    idx = rng.choice(len(act), budget, replace=False)
    return idx


def cribler_ia(X, act, budget, batch, explo, rng):
    tested = list(rng.choice(len(act), max(batch, 40), replace=False))
    while len(tested) < budget:
        score = modele(X, np.array(tested), act[tested], explo)
        score[tested] = -np.inf
        k = min(batch, budget - len(tested))
        tested += list(np.argsort(score)[-k:])
    return np.array(tested)


def meilleur_au_fil_des_tests(act, idx):
    return np.maximum.accumulate(act[idx])


# ---------- Simulation ----------
if go or "res" not in st.session_state:
    rng = np.random.default_rng(int(seed))
    X, act = creer_espace(n_mol, rng)
    idx_h = cribler_hasard(act, budget, rng)
    idx_ia = cribler_ia(X, act, budget, batch, explo, rng)
    st.session_state["res"] = (X, act, idx_h, idx_ia)

X, act, idx_h, idx_ia = st.session_state["res"]
seuil = 0.8 * act.max()          # "bon candidat" = au moins 80 % du meilleur
n_bons = int((act >= seuil).sum())

# ---------- Résultats ----------
c1, c2, c3 = st.columns(3)
c1.metric("Bons candidats dans l'espace", n_bons, f"sur {n_mol} molécules")
hits_h = int((act[idx_h] >= seuil).sum())
hits_ia = int((act[idx_ia] >= seuil).sum())
c2.metric("Bons candidats trouvés (hasard)", hits_h)
c3.metric("Bons candidats trouvés (IA)", hits_ia, f"{hits_ia - hits_h:+d} vs hasard")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for a, titre, idx in [(ax[0], "Criblage au hasard", idx_h),
                      (ax[1], "Criblage guidé par IA", idx_ia)]:
    a.scatter(X[:, 0], X[:, 1], c=act, s=4, cmap="Blues", alpha=0.5)
    a.scatter(X[idx, 0], X[idx, 1], s=14, c="red", label="testées")
    a.set_title(titre)
    a.set_xlabel("Descripteur 1")
    a.set_ylabel("Descripteur 2")
    a.legend(loc="upper right")

x = np.arange(1, budget + 1)
ax[2].plot(x, meilleur_au_fil_des_tests(act, idx_h), label="Hasard", color="gray")
ax[2].plot(x, meilleur_au_fil_des_tests(act, idx_ia), label="IA", color="#1f3a93")
ax[2].axhline(seuil, ls="--", color="green", label="Seuil 'bon candidat'")
ax[2].set_title("Meilleure activité trouvée")
ax[2].set_xlabel("Nombre de tests au laboratoire")
ax[2].set_ylabel("Activité")
ax[2].legend()
plt.tight_layout()
st.pyplot(fig)

st.markdown(
    """
**Lecture** : chaque point est une molécule ; les zones foncées sont les
molécules efficaces contre la cible. Les points rouges sont celles qu'on a
testées. L'IA apprend des tests précédents et concentre les suivants dans les
zones prometteuses, alors que le hasard gaspille des tests.
Dans la réalité, l'espace chimique contient environ 10⁶⁰ molécules :
le hasard n'a aucune chance, d'où l'intérêt de l'IA.
"""
)s
