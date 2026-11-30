# Roteiro da apresentação (10–15 min)

Repo: https://github.com/ifsc-sj-projetos-ia/2026-2-classificador-cogumelos  
Colab: https://colab.research.google.com/drive/1tzdU5cA7oU-RHvO2LIfpQ8EIyr6yoThm?usp=sharing

Antes de começar: abre o Colab já executado e o GitHub numa aba.

---

## Slide 1 — Problema (2 min)

Fala:
> “O projeto classifica cogumelos como comestíveis ou venenosos a partir de atributos categóricos (odor, chapéu, habitat…). É um problema clássico de classificação binária. O impacto prático, em tese, seria apoio à triagem — mas deixo claro que é só experimento acadêmico, não pra usar no mato.”

Mostra: título do README no GitHub.

---

## Slide 2 — Dados (3 min)

Fala:
> “Usei o dataset Mushroom da UCI: 8124 amostras, 22 atributos categóricos. As classes estão equilibradas, perto de 50/50. Limpei valores `?`, tirei a coluna veil-type que não tinha informação, e separei 60% treino, 20% validação e 20% teste.”

Mostra: figura `results/01_exploracao.png` (classes + odor).  
Fala: “O odor já separa bastante as classes.”

---

## Slide 3 — Abordagem (2 min)

Fala:
> “Comparei técnicas da disciplina: Dummy, Regressão Logística, Árvore, Random Forest, SVM e KNN. Critério de escolha foi o F1 da classe venenoso na validação, porque o pior erro é chamar venenoso de comestível. Em empate, fiquei com o modelo mais simples.”

Mostra: figura `results/02_validacao.png`.

---

## Slide 4 — Demo (5 min)

Fala enquanto mostra o Colab:
1. Célula do download / shape do dataset  
2. Gráfico de exploração  
3. Tabela de comparação dos modelos  
4. Matriz de confusão do teste  

Texto pronto:
> “Cinco modelos empataram com F1 1,0 na validação. Escolhi Regressão Logística. No teste ficou accuracy 99,94%, recall de venenoso 99,87%. Teve 1 erro em 1625 amostras.”

---

## Slide 5 — Ética, lições e próximos passos (3 min)

Fala:
> “Mesmo com métrica alta, não dá pra usar isso em cogumelo real: a base é antiga, cobre poucas espécies e um falso negativo é perigoso. O que aprendi foi montar o pipeline completo e comparar modelos de forma justa, com validação separada do teste. Próximo passo seria outra base mais difícil ou um app só educacional, com aviso bem claro.”

Fecha com os links do GitHub e do Colab.

---

## Checklist no dia

- [ ] Colab aberto e células já executadas  
- [ ] GitHub aberto no README  
- [ ] Figuras de `results/` à mão se o Colab falhar  
- [ ] Falar pausado; não ler o relatório inteiro  
