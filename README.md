# 2026-2-classificador-cogumelos

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tzdU5cA7oU-RHvO2LIfpQ8EIyr6yoThm?usp=sharing)
[![Licença MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Projeto final de **ICD — Introdução à Ciência de Dados** (IFSC São José, 2026.2).

Classificação binária: prever se um cogumelo é **comestível** (`e`) ou **venenoso** (`p`) a partir de atributos categóricos.

- Python, pandas, scikit-learn, matplotlib, seaborn
- Roda em CPU (local ou Google Colab)
- Compara técnicas vistas na disciplina: Dummy, Regressão Logística, Árvore, Random Forest, SVM e KNN

> Experimento acadêmico com dataset público. Não use pra decidir se um cogumelo real é seguro pra comer.

**Links**
- Notebook no Colab: https://colab.research.google.com/drive/1tzdU5cA7oU-RHvO2LIfpQ8EIyr6yoThm?usp=sharing
- Roteiro da apresentação: [`apresentacao.md`](apresentacao.md)
- Relatório: [`relatorio.md`](relatorio.md)

## Dataset

Fonte: [UCI Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom) — 8.124 amostras, 22 atributos categóricos + classe.

Limpeza:
- `?` → `desconhecido` (principalmente em `stalk-root`)
- remoção de duplicatas
- remoção de `veil-type` (valor único)

Split estratificado 60/20/20 (treino / validação / teste), semente 42.

## Modelos

| Modelo | Papel |
| --- | --- |
| Dummy (mais frequente) | referência ingênua |
| Regressão Logística | baseline linear simples |
| Árvore de Decisão | regras não lineares |
| Random Forest | ensemble de árvores |
| SVM (linear) | margem máxima |
| KNN | vizinhos mais próximos |

Critério de escolha: **maior F1 da classe venenoso na validação**. Em empate, fica o modelo mais simples. O teste só entra no final.

## Resultados (execução de referência)

| Modelo | F1 validação | Recall val |
| --- | ---: | ---: |
| **Regressão Logística** | **1,000** | **1,000** |
| Árvore de Decisão | 1,000 | 1,000 |
| KNN | 1,000 | 1,000 |
| Random Forest | 1,000 | 1,000 |
| SVM (linear) | 1,000 | 1,000 |
| Dummy | 0,000 | 0,000 |

**Selecionado:** Regressão Logística (desempate por simplicidade).

No **teste**: accuracy **99,94%**, precision **1,000**, recall venenoso **99,87%**, F1 **99,94%**.

![Exploração](results/01_exploracao.png)

![Validação](results/02_validacao.png)

![Matriz de confusão](results/03_matriz_teste.png)

Métricas completas em [`results/metrics.json`](results/metrics.json).

## Como executar

### Google Colab (mais fácil)

Abra o notebook pronto:  
https://colab.research.google.com/drive/1tzdU5cA7oU-RHvO2LIfpQ8EIyr6yoThm?usp=sharing  

Ou baixe [`notebooks/01_mushroom_classifier.ipynb`](notebooks/01_mushroom_classifier.ipynb) e faça upload no Colab → **Executar tudo**.

### Local

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-classificador-cogumelos.git
cd 2026-2-classificador-cogumelos
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/01_mushroom_classifier.ipynb
```

## Estrutura

```
├── notebooks/01_mushroom_classifier.ipynb
├── results/          # figuras + metrics.json
├── scripts/
├── apresentacao.md   # roteiro 10-15 min
├── relatorio.md
├── requirements.txt
├── LICENSE
└── README.md
```

## Autor

João Pedro Callegaro Guimarães — ICD / ADS — IFSC Campus São José — 2026.2
