# Procedência e limites da pesquisa

- Origem: Censo Escolar 2025, importado pelo pesquisador no PostgreSQL; os arquivos distribuídos aqui são derivados de consultas SQL somente de leitura.
- Filtros: município 2304400 (Fortaleza), dependência 3 (municipal), funcionamento 1 (atividade), escolarização 1 e déficit de salas maior que zero.
- 337 registros municipais; 18 paralisados; 7 em atividade sem escolarização; 312 elegíveis antes da exclusão de um registro atípico; 311 no conjunto analítico; 272 com déficit.
- Exclusão analítica: INEP 23256761, Escola Municipal Raimundo Moreira Sena (86 salas), por valor atípico não validado; não implica erro de digitação comprovado.
- Amostra final: 272 candidatas; 4.095 salas pendentes de climatização.
- Custos **não observados**: R$ 9.000, R$ 15.000, R$ 25.000 por sala; cenário misto atribui categorias de forma pseudoaleatória com probabilidades 50%, 35%, 15%, semente 20251107. Não inclui, necessariamente, grandes obras elétricas compartilhadas.
- Matrículas servem de critério secundário e não equivalem à quantidade exata de beneficiários diretos.
- Problema lexicográfico: primeiro maximizar escolas concluídas; entre empates, maximizar matrículas.
- Tempo de primeira chegada expresso em tentativas de transição; comparar com tempo de CPU requer incluir custos de diagnóstico de vizinhança, geração de propostas e cache.
- Resultados de 30+30 instâncias são exploratórios e dependem da especificação dos operadores, orçamento, semente e início. Não provar generalização, novidade ou superioridade sem validação adicional.
- As tabelas existentes são artefatos de execução anterior: o usuário deve regenerar e comparar no mesmo ambiente; resultados não são certificação independente de qualidade científica.
- Banco original PostgreSQL não é modificado por nenhum script de execução.
