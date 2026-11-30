# Relatório — Classificador de Cogumelos

## 1. Problema

O objetivo é classificar cogumelos da família *Agaricus/Lepiota* em **comestível** ou **venenoso** usando só atributos morfológicos categóricos (formato do chapéu, odor, habitat, etc.).

A classe positiva no experimento é **venenoso** (`p = 1`). O erro mais grave é o falso negativo: chamar um cogumelo venenoso de comestível. Por isso a seleção do modelo usa o F1 da classe venenoso na validação (e o recall dessa classe é reportado junto).

Escopo acadêmico: não é um app, não é recomendação alimentar e não substitui identificação botânica.

## 2. Dados

- Fonte: UCI Machine Learning Repository — Mushroom
- Tamanho bruto: 8.124 linhas × 23 colunas (22 atributos + classe)
- Tipos: 100% categóricos
- Classes: ~51,8% comestível (`e`) e ~48,2% venenoso (`p`) — bem balanceado

### Limpeza

1. Substituir `?` por `desconhecido` (valores ausentes codificados; concentrados em `stalk-root`)
2. Remover duplicatas (nenhuma após a troca, na execução de referência)
3. Remover `veil-type` (um único valor — sem informação)

Restaram **8.124** linhas e **21** atributos preditivos.

### Exploração

O atributo `odor` separa bem as classes: alguns odores aparecem quase só em venenosos, e a ausência de odor (`n`) concentra muitos comestíveis. Isso já tinha aparecido na exploração das atividades da disciplina e volta a aparecer na importância/coeficientes do modelo final.

## 3. Preparação

1. `LabelEncoder` no alvo: `e → 0`, `p → 1`
2. `OneHotEncoder` nos atributos (dentro de `Pipeline`/`ColumnTransformer`)
3. Split estratificado **60% / 20% / 20%** (treino / validação / teste), `random_state=42`
   - treino: 4.874
   - validação: 1.625
   - teste: 1.625

Não usei o teste pra escolher modelo nem hiperparâmetro.

## 4. Modelos e critério

| Modelo | Configuração usada |
| --- | --- |
| Dummy | `most_frequent` |
| Regressão Logística | `max_iter=1000` |
| Árvore | `max_depth=8`, `min_samples_leaf=5` |
| Random Forest | 100 árvores, `max_depth=10`, `max_features=sqrt` |
| SVM | kernel linear, `C=1` |
| KNN | `k=5`, `weights=distance` |

Critério: maior **F1 da classe venenoso na validação**.  
Desempate: modelo mais simples (Regressão Logística → Árvore → KNN → RF → SVM; Dummy por último).

## 5. Resultados

### Validação

Cinco modelos (todos menos o Dummy) empataram com F1 = 1,0 e recall = 1,0. O Dummy ficou com F1 = 0 (sempre prevê a classe majoritária / comestível).

Isso confirma que, depois do one-hot, o problema é quase linearmente separável — coerente com as atividades de SVM, árvore, RF e KNN no mesmo dataset.

### Teste (modelo escolhido: Regressão Logística)

| Métrica | Valor |
| --- | ---: |
| Accuracy | 0,9994 |
| Precision (venenoso) | 1,0000 |
| Recall (venenoso) | 0,9987 |
| F1 (venenoso) | 0,9994 |

Houve **1 erro** em 1.625 amostras de teste (um venenoso classificado como comestível). A precision perfeita na classe venenoso significa que, quando o modelo disse “venenoso”, acertou; o único falha foi um falso negativo.

Os coeficientes de maior magnitude concentram categorias de `odor` e atributos de haste/esporos — alinhado com a exploração.

## 6. Discussão

- O Dummy mostra que “chutar a classe mais comum” não resolve (F1 0 na classe de interesse).
- Empate em 100% na validação não é “erro de experimento”: o dataset Mushroom é clássico justamente por ser bem separável.
- Preferir Regressão Logística no desempate evita escolher um modelo mais pesado sem ganho de F1.
- Se o problema fosse menos separável, faria sentido grid search / validação cruzada; aqui o ganho seria mínimo.

## 7. Limitações

- Uma única divisão treino/val/teste (sem intervalo de confiança)
- Dataset antigo e “fácil”; desempenho alto não generaliza pra identificação no campo
- One-hot aumenta bastante a dimensionalidade (centenas de colunas binárias)

## 8. Análise ética e cuidados de uso

O sistema classifica atributos de um dataset histórico de laboratório. **Não deve ser usado para decidir se um cogumelo encontrado na natureza é seguro para consumo.** Erro de falso negativo (venenoso previsto como comestível) pode ter consequência grave; por isso o experimento prioriza recall/F1 da classe venenoso, mas isso não elimina o risco em cenário real.

Pontos de atenção:
- **Viés / cobertura dos dados:** a base cobre espécies específicas (*Agaricus* / *Lepiota*) descritas na documentação da UCI. Não representa todas as espécies nem condições de coleta no campo (iluminação, dano, estágio de crescimento).
- **Rótulos e responsabilidade:** os rótulos vieram da base pública; o modelo só reproduz padrões estatísticos desses rótulos. Não há validação botânica independente neste projeto.
- **Uso indevido:** publicar um score alto pode passar falsa segurança. O README e este relatório deixam explícito o caráter acadêmico.
- **Privacidade:** não há dados pessoais; a base é pública (UCI).
- **Transparência:** o código, as métricas e a escolha do modelo estão no repositório (MIT), para permitir auditoria e reprodução.

Cuidados práticos: qualquer aplicação futura exigiria dados mais representativos, validação com especialista e, no mínimo, política de “na dúvida, classificar como risco” — o que este protótipo **não** implementa como produto.

## 9. Conclusão

O pipeline completo (limpeza → exploração → comparação de modelos da disciplina → avaliação no teste) funciona de ponta a ponta. O modelo recomendado neste experimento é a **Regressão Logística**, com F1 ≈ 0,999 no teste e recall de venenoso ≈ 0,999.

Arquivos de suporte: `results/metrics.json` e figuras em `results/`.
