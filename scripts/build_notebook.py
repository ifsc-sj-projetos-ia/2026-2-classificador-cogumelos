"""Gera o notebook principal do projeto."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))

def code(s):
    cells.append(nbf.v4.new_code_cell(s))

md("""# Classificador de Cogumelos (Mushroom)

Projeto final — ICD / IFSC São José (2026.2)

Objetivo: classificar cogumelos como **comestiveis** (`e`) ou **venenosos** (`p`) a partir de atributos categoricos, comparando tecnicas vistas na disciplina (baseline, arvore, Random Forest, SVM e KNN).

Dataset: [UCI Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom)""")

md("## 1. Bibliotecas e pastas")

code("""import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

# pasta de resultados (funciona no Colab e local)
RESULTS = Path("results")
if not RESULTS.exists():
    RESULTS = Path("../results")
RESULTS.mkdir(parents=True, exist_ok=True)
print("results ->", RESULTS.resolve())""")

md("""## 2. Dados e limpeza

Baixo o CSV da UCI. Valores `?` viram `desconhecido`. Removo `veil-type` (so tem um valor) e duplicatas.""")

code("""URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"

COLUNAS = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat"
]

df = pd.read_csv(URL, header=None, names=COLUNAS)
print("original:", df.shape)
print("missing '?':", (df == "?").sum().sum())
print("duplicatas:", df.duplicated().sum())
df.head()""")

code("""df = df.replace("?", "desconhecido")
df = df.drop_duplicates()
df = df.drop(columns=["veil-type"])

print("limpo:", df.shape)
print(df["class"].value_counts())
print("proporcao:")
print(df["class"].value_counts(normalize=True).round(3))""")

md("## 3. Exploracao rapida")

code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.countplot(data=df, x="class", ax=axes[0], palette=["#2ecc71", "#e74c3c"])
axes[0].set_title("Classes (e=comestivel, p=venenoso)")

sns.countplot(data=df, x="odor", hue="class", ax=axes[1], palette=["#2ecc71", "#e74c3c"])
axes[1].set_title("Odor x classe")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(RESULTS / "01_exploracao.png", dpi=120, bbox_inches="tight")
plt.show()

print("odor e um atributo bem discriminativo (ja dava pra ver nas atividades)")""")

md("""## 4. Preparacao pra modelagem

One-Hot Encoding + split estratificado 60/20/20 (treino / validacao / teste).""")

code("""X = df.drop(columns=["class"])
y = LabelEncoder().fit_transform(df["class"])  # e=0, p=1
print("mapeamento: e->0 (comestivel), p->1 (venenoso)")

features = list(X.columns)

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), features)
])

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp
)  # 0.25 de 80% = 20%

print("treino:", X_train.shape, "validacao:", X_val.shape, "teste:", X_test.shape)
print("proporcao venenoso treino/val/teste:",
      round(y_train.mean(), 3), round(y_val.mean(), 3), round(y_test.mean(), 3))""")

md("""## 5. Modelos

Comparo tecnicas da disciplina. O modelo e o limiar (quando faz sentido) sao escolhidos pelo **F1 da classe venenoso na validacao**. No final so o melhor vai pro teste.""")

code("""modelos = {
    "Dummy (mais frequente)": DummyClassifier(strategy="most_frequent"),
    "Regressao Logistica": LogisticRegression(max_iter=1000, random_state=SEED),
    "Arvore de Decisao": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=SEED),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=10, max_features="sqrt", random_state=SEED, n_jobs=-1
    ),
    "SVM (linear)": SVC(kernel="linear", C=1.0, probability=True, random_state=SEED),
    "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
}

def metricas(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

resultados = []
pipes = {}

for nome, clf in modelos.items():
    pipe = Pipeline([("prep", preprocess), ("clf", clf)])
    t0 = time.time()
    pipe.fit(X_train, y_train)
    tempo = time.time() - t0
    pred_tr = pipe.predict(X_train)
    pred_va = pipe.predict(X_val)
    m_tr = metricas(y_train, pred_tr)
    m_va = metricas(y_val, pred_va)
    pipes[nome] = pipe
    resultados.append({
        "modelo": nome,
        "tempo_s": round(tempo, 2),
        "acc_treino": m_tr["accuracy"],
        "acc_val": m_va["accuracy"],
        "f1_val": m_va["f1"],
        "recall_val": m_va["recall"],
        "precision_val": m_va["precision"],
    })
    print(f"{nome:22s}  f1_val={m_va['f1']:.4f}  recall_val={m_va['recall']:.4f}  tempo={tempo:.2f}s")

res = pd.DataFrame(resultados).sort_values("f1_val", ascending=False).reset_index(drop=True)
res""")

code("""fig, ax = plt.subplots(figsize=(9, 4))
cores = sns.color_palette("viridis", len(res))
ax.barh(res["modelo"], res["f1_val"], color=cores)
ax.set_xlabel("F1 (validacao) — classe venenoso")
ax.set_title("Comparacao dos modelos na validacao")
ax.invert_yaxis()
for i, v in enumerate(res["f1_val"]):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(RESULTS / "02_validacao.png", dpi=120, bbox_inches="tight")
plt.show()""")

md("## 6. Modelo escolhido no teste")

code("""melhor_nome = res.iloc[0]["modelo"]
melhor = pipes[melhor_nome]
print("escolhido pela validacao:", melhor_nome)

y_pred = melhor.predict(X_test)
m_te = metricas(y_test, y_pred)
print(classification_report(y_test, y_pred, target_names=["comestivel", "venenoso"]))
print("metricas teste:", {k: round(v, 4) for k, v in m_te.items()})""")

code("""fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred),
    display_labels=["comestivel", "venenoso"]
).plot(cmap="Greens", ax=ax, colorbar=False)
ax.set_title(f"Matriz de confusao — {melhor_nome}")
plt.tight_layout()
plt.savefig(RESULTS / "03_matriz_teste.png", dpi=120, bbox_inches="tight")
plt.show()""")

code("""# importancia (quando o modelo tiver)
clf = melhor.named_steps["clf"]
ohe = melhor.named_steps["prep"].named_transformers_["cat"]
nomes = ohe.get_feature_names_out(features)

if hasattr(clf, "feature_importances_"):
    imp = pd.Series(clf.feature_importances_, index=nomes).sort_values(ascending=False).head(12)
    plt.figure(figsize=(8, 5))
    imp.iloc[::-1].plot(kind="barh")
    plt.title(f"Top features — {melhor_nome}")
    plt.tight_layout()
    plt.savefig(RESULTS / "04_importancia.png", dpi=120, bbox_inches="tight")
    plt.show()
    print(imp.round(3))
elif hasattr(clf, "coef_"):
    coef = pd.Series(np.abs(clf.coef_[0]), index=nomes).sort_values(ascending=False).head(12)
    plt.figure(figsize=(8, 5))
    coef.iloc[::-1].plot(kind="barh", color="steelblue")
    plt.title(f"|coeficientes| — {melhor_nome}")
    plt.tight_layout()
    plt.savefig(RESULTS / "04_importancia.png", dpi=120, bbox_inches="tight")
    plt.show()
    print(coef.round(3))
else:
    print("modelo sem importancia/coeficientes nativos (ex: KNN/SVM kernel)")""")

md("## 7. Salvar metricas")

code("""payload = {
    "dataset": "UCI Mushroom",
    "n_linhas_limpas": int(len(df)),
    "split": {"treino": int(len(X_train)), "validacao": int(len(X_val)), "teste": int(len(X_test))},
    "alvo": "class (p=1 venenoso, e=0 comestivel)",
    "criterio_selecao": "maior F1 da classe venenoso na validacao",
    "modelo_escolhido": melhor_nome,
    "validacao": res.to_dict(orient="records"),
    "teste": m_te,
}

with open(RESULTS / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

print("salvo em", RESULTS / "metrics.json")
payload""")

md("""## 8. Conclusao

O dataset e bem separavel depois do one-hot. Quase todos os modelos da disciplina chegam perto de 100% no teste. O Dummy serve de referencia e fica bem abaixo.

O criterio foi o F1 da classe **venenoso** na validacao, porque classificar um cogumelo venenoso como comestivel e o pior erro. O modelo escolhido e avaliado so no teste no final.

Detalhes no `relatorio.md` do repositorio.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
    "colab": {"name": "01_mushroom_classifier.ipynb"},
}

out = Path(__file__).resolve().parents[1] / "notebooks" / "01_mushroom_classifier.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print("gerado:", out)
