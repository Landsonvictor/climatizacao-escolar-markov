# Relatório de reprodução — 18 de novembro de 2026

- 21 scripts executados com código de saída zero; logs disponíveis neste diretório.
- 38 tabelas confrontadas com os resultados anteriores: 34 coincidentes, quatro divergentes apenas em medidas de CPU. Tolerâncias relativa e absoluta de 1e-7.
- Base reproduzida: 272 escolas; 4.095 salas; 202.601 matrículas; custo misto simulado de R$ 55.407.000.
- Otimização exata: 68, 110 e 144 escolas, gap zero, para os três orçamentos.
- Validação independente: cinco melhorias, duas pioras e 23 empates; ganho relativo médio de 0,4485%.
- Filtro de mobilidade versus adaptativo anterior: dois ganhos, uma piora, 27 empates; teste de sinais p=1.
- 2.700 execuções completas: todos os alvos alcançados dentro do limite de 25.000 tentativas; 1-swap menor mediana de CPU nos três tamanhos nesta execução.
- Correção de portabilidade: caminho absoluto em comparar_filtro_adaptativo.py substituído pelo caminho relativo ao próprio script.
- Notebook: núcleo de verificação e primeira instância testados localmente; serviço Colab não foi executado diretamente.
- Repositório remoto não criado. Export bibliográfico retirado da distribuição para evitar compartilhamento desnecessário de metadados de terceiros.
- Os dados são derivados do Censo Escolar, não uma auditoria externa do INEP. Custos simulados. Originalidade ainda por verificar. PostgreSQL e checklist não modificados.
