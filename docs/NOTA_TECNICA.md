# Verificação de ergodicidade e absorção — etapa adicional

## Escopo e reprodutibilidade

Esta extensão **não altera** o Censo, os custos simulados, o PostgreSQL ou os resultados históricos. Reutiliza `instance`, `kernel`, `expected_time` e `sample_instance` dos scripts existentes. Mantém as 30 instâncias de desenvolvimento já amostradas (10 de cada tamanho n = 8, 10 e 12). Os 60 casos correspondem a 30 instâncias × 2 operadores, **não** a 60 amostras independentes.

Para executar, colocar `verificar_ergodicidade_absorcao.py` na raiz do projeto (com o CSV e os scripts históricos) e usar:

```bash
python verificar_ergodicidade_absorcao.py
```

Saídas: `auditoria_absorcao_60_casos.csv` e `auditoria_absorcao_resumo.csv`.

## Espaço de estados e prova

Para custos não negativos c_i e orçamento L, seja k o maior número de escolas que cabe no orçamento. O espaço de estados é E_k = {S ⊆ {1,...,n}: |S| = k e soma_{i∈S} c_i ≤ L}. O objetivo lexicográfico original é maximizar (|S|, matrículas(S)). Definimos O ⊆ E_k como os estados de matrículas máximas.

**Proposição (conectividade por 1-swap).** O grafo não direcionado com vértices E_k e arestas entre soluções que diferem por retirar uma escola e adicionar outra é conexo.

**Demonstração.** Seja C um subconjunto formado pelas k escolas de menor custo, com desempate determinístico. Como existe alguma solução viável de tamanho k, C também é viável. Tome S ∈ E_k, S ≠ C. Há um elemento a ∈ S\\C e um elemento b ∈ C\\S com c_b ≤ c_a (de fato, qualquer escola em C possui custo não maior que qualquer escola fora de C, desconsiderando os empates, nos quais vale igualdade). O estado S' = (S\\{a})∪{b} tem cardinalidade k, custo não maior que S e, portanto, é viável. Cada passo aumenta |S∩C| em um; assim, uma sequência finita de 1-swaps viáveis leva S até C. Como movimentos 1-swap são reversíveis no grafo de viabilidade, quaisquer S e T estão conectados por um caminho via C. QED.

O kernel 1-swap atribui probabilidade estritamente positiva a toda aresta do grafo, logo é irreducível. Há permanência explícita ≥ 1/2 em todos os estados, logo é aperiódico. Sendo finito, é ergódico. Para P_h = (1-α)P_1 + αP_2 com 0 ≤ α < 1, todas as arestas de P_1 continuam com probabilidade positiva, e a permanência é preservada; portanto P_h também é ergódico. O caso α=1 não está coberto.

**Critério de terminação.** Terminar na primeira entrada em O. Na cadeia modificada, tornar todo o estado de O absorvente. Com transientes antes dos ótimos, P* = [[Q,R],[0,I]]. A irreducibilidade finita da cadeia original garante absorção quase certa em O. A matriz fundamental N=(I-Q)^(-1), as probabilidades B=NR e os tempos esperados t=N1 existem. O tempo de absorção desde o estado inicial coincide exatamente com o tempo de primeira chegada ao conjunto O calculado para a cadeia original.

## Resultados (desenvolvimento)

- 60/60 matrizes são estocásticas, irreducíveis e aperiódicas.
- Em todos os estados transientes a soma das probabilidades na **matriz completa** B é 1 dentro da tolerância numérica.
- Nos 60 casos a probabilidade total de absorção desde o estado inicial é 1.
- O tempo esperado de absorção coincide com `expected_time` dentro da tolerância numérica (maior discrepância ≈ 1,4×10⁻¹² tentativas).
- Medianas 1-swap / híbrido: n=8: 47,40 / 76,75; n=10: 96,59 / 151,16; n=12: 271,64 / 382,34.
- A verificação computacional **não substitui** a demonstração analítica e não constitui uma nova amostra independente.

## Limitações

A propriedade demonstrada aplica-se ao espaço completo E_k de cardinalidade máxima, não automaticamente a cadeias com mudanças de cardinalidade, custos dependentes da solução, novas restrições combinatórias ou políticas adaptativas que possam remover todas as transições 1-swap em algum estado. Tampouco implica que o híbrido seja mais rápido; os resultados atuais indicam o contrário nas medianas observadas.
