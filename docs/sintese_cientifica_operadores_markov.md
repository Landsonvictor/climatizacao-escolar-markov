# Síntese auditável — operadores de troca e tempo esperado de primeira chegada

**Projeto:** alocação de orçamento para climatização de escolas municipais de Fortaleza — Censo Escolar 2025.

**Data:** 7 de novembro de 2026.

## Pergunta científica

Em que condições operadores 1-swap, 2-swap e estratégias de seleção dependentes do estado reduzem o tempo esperado de primeira chegada à alocação lexicograficamente ótima?

**Objetivo lexicográfico:** primeiro, maximizar o número de escolas integralmente climatizadas; entre soluções com o mesmo número de escolas, maximizar matrículas abrangidas; respeitar orçamento.

## Origem e limitações

- Dados de infraestrutura e matrícula: Censo Escolar 2025, filtrado para escolas municipais em atividade que oferecem escolarização, com déficit de climatização.
- População analítica: 311 escolas; candidatas com déficit: 272; salas pendentes: 4.095. Um registro atípico (CO_ENTIDADE 23256761, 86 salas) foi retirado *somente* da amostra analítica e deve ser apresentado como exclusão não comprovada por inspeção externa.
- Custos: R$ 9.000, R$ 15.000 e R$ 25.000 por sala, **hipóteses simuladas**, não observações de engenharia, orçamento ou gasto municipal.
- Instâncias pequenas: tamanhos n=8, 10 e 12; a fase de construção usa ordenação de custo. As cadeias da fase de troca operam sobre estados com cardinalidade máxima, não sobre toda a busca desde o vazio.
- Unidade temporal: *tentativas de movimento*, incluindo auto-transições, e não segundos de CPU. O custo de enumerar vizinhos e de avaliar critérios de ativação **não** está incluído.
- A amostragem repetida usa escolas retiradas de uma mesma base, portanto não representa replicação por municípios ou por anos independentes.

## Matriz dos operadores

| Método | Regra | Força observada | Limitação identificada |
|---|---|---|---|
| Flip desde conjunto vazio | Incluir/remover uma escola | Referência estocástica com construção integrada | Não começa da mesma solução do 1-swap, então a comparação é assimétrica |
| Guloso + 1-swap livre | Constrói cardinalidade máxima e troca uma escola por outra | Referência consistente, com chegada finita nos casos analisados | Movimentos maiores podem escapar de ótimos locais em um único passo |
| Guloso + 1-swap melhorante | Só aceita aumentos imediatos de matrículas | Pode reduzir avaliações inúteis | Pode ficar preso em ótimo local subótimo |
| Guloso + 2-swap livre | Troca duas selecionadas por duas não selecionadas | Atravessa alguns ótimos locais de 1-swap | Cadeia pode ser desconexa; tempo infinito em 7/30 instâncias de desenvolvimento |
| Guloso + híbrido 50/50 | Mistura 1-swap e 2-swap uniformemente | Preserva caminhos de 1-swap | Mais lento que 1-swap em 22/30, melhor em 1/30, 7 empates no desenvolvimento |
| Guloso + adaptativo anterior | 2-swap apenas quando não há melhoria por 1-swap | Ganhou em 7/30 do desenvolvimento | No conjunto independente ganhou 5, perdeu 2 e empatou 23 |
| Guloso + regra de mobilidade | Ativa 2-swap em estado sem melhoria por 1-swap quando v2/v1 >= 0,20 | Ganhou 3/30 no novo conjunto, perdeu 2, empatou 25 | Ganhos modestos; custo de diagnóstico não contabilizado |

**Importante:** a comparação adaptativo anterior × regra de mobilidade só é válida quando ambos usam *exatamente as mesmas instâncias* (escolas, orçamento, ponto inicial e gerador). O arquivo `results/comparacao_pareada_corrigida.csv` recompõe essa comparação no conjunto novo utilizado para a regra de mobilidade. Não combinar linhas com iguais n e rep de amostras que tiveram sementes diferentes.

## Comparação pareada auditada — 30 instâncias do teste da regra de mobilidade

| Comparação | Regra nova melhora | Regra nova piora | Empata | Diferença média no tempo esperado (nova menos referência) | p bilateral, teste exato de sinais (excluindo empates) |
|---|---:|---:|---:|---:|---:|
| Mobilidade vs adaptativo anterior | 2 | 1 | 27 | -0,776 tentativas | 1,000 |
| Mobilidade vs 1-swap | 3 | 2 | 25 | -0,464 tentativas | 1,000 |

As diferenças médias foram calculadas por pareamento. Nenhum dos dois testes fornece evidência estatística de superioridade da regra de mobilidade. O teste de sinais possui baixa potência com tão poucos pares não empatados. Não é uma prova de equivalência.

## Cadeia de Markov e rigor

Para kernel com conjunto ótimo tornado absorvente, se a chegada ao alvo ocorre com probabilidade 1 e Q é a submatriz transitória, o tempo esperado é

\[\mathbf t=(I-Q)^{-1}\mathbf 1.\]

Se há classe fechada alcançável sem estados ótimos, o tempo esperado pode ser infinito. A regra de seleção dependente só do estado mantém a propriedade de Markov. A identidade de sensibilidade

\[\mathbf t_A-\mathbf t_1=(I-Q_A)^{-1}(Q_A-Q_1)\mathbf t_1\]

é uma identidade conhecida, **não** uma alegação de contribuição inédita.

## Decisão metodológica

**Não afirmar que inventamos operador superior.** A contribuição mais defensável nesta etapa é a caracterização teórica e experimental de quando movimentos de troca ampliados ajudam, prejudicam ou tornam o ótimo inacessível, com tratamento correto de tempos infinitos e contabilidade de transições.

Antes de afirmar robustez, ainda é necessário: (1) replicação externa e mais instâncias; (2) métricas de tempo de CPU e avaliações de vizinhança; (3) procedimentos estatísticos com comparações pareadas e intervalos de incerteza; (4) conferência e organização integral do pipeline reprodutível no GitHub/Colab; (5) confrontar contribuição e operadores já publicados na literatura.

## Arquivos que reproduzem esta síntese

- `scripts/consolidar_e_auditar_markov.py`: reconstrói kernels do 1-swap e do adaptativo anterior nas novas instâncias e confronta com o CSV da regra de mobilidade.
- `results/comparacao_pareada_corrigida.csv`: linhas comparáveis nas mesmas 30 instâncias.
- `results/resumo_comparacao_pareada_corrigida.csv`: contagens, diferenças médias, teste exato dos sinais.
- `results/resultados_30_instancias_markov.csv`, `results/resultados_comparacao_operadores_swap.csv`, `results/resultados_swap_adaptativo_30_instancias.csv`, `results/validacao_independente_30_instancias.csv`, `results/resultados_regra_mobilidade.csv`: resultados de fases anteriores.

**Integridade:** nenhum comando modifica PostgreSQL. O checklist de etapas do projeto não foi atualizado.
