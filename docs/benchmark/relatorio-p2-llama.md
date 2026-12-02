# Relatório P2 do llama.cpp

O gerador offline lê uma campanha completa em results/p2-llama e grava
report.json, report.md, requests.csv, paired-differences.csv e figuras
em results/p2-llama/report. Não envia pedidos ao runtime nem altera o
manifesto. A dependência de gráficos fica separada do ambiente base.

Comandos:

    make report-p2-llama

Para inspecionar uma validação reduzida:

    make report-p2-smoke-llama

O relatório de smoke é marcado como validação técnica, não resultado
acadêmico. A geração exige manifest.complete=true, campanha P2 e declaração
de uma requisição por vez. Uma campanha incompleta fica disponível para
diagnóstico, mas não recebe resumo de resultado.

## Conteúdo

O resumo apresenta, por condição/contexto, tentativas, respostas válidas,
falhas, cobertura, n, média, mediana e desvio-padrão amostral de TTFT, geração,
decode, taxa efetiva, E2E e contagens de tokens. Os dados de tuning também são
separados por bloco, fator e configuração.

Na confirmação, A é a configuração baseline e B é a selecionada no tuning.
paired-differences.csv conserva diferenças B−A por par e contexto; o relatório
agrega diferenças válidas por contexto. Um par incompleto não recebe delta.
Não há teste inferencial nem afirmação de significância estatística.

TTFT é medido pelo cliente do início do pedido ao primeiro conteúdo SSE.
Decode é (N−1)/(t_último−t_primeiro) quando há contagem de saída e pelo menos
dois tokens observados. A taxa efetiva é N/E2E. Elas descrevem intervalos
diferentes. Campos internos de prefill/eval só aparecem se a fonte os fornecer.

A telemetria é uma amostragem temporal de GPU e host, agrupada pelas fases
marcadas pelo sampler. Uma lacuna de amostragem não significa consumo zero nem
identifica um gargalo. As figuras ausentes são explicitamente listadas no
relatório quando a série não existe ou não contém valores utilizáveis.

## Dependência de figuras

make bench-p2-llama, make report-p2-llama e
make report-p2-smoke-llama preparam requirements-p2-report.txt antes da
campanha ou da geração local. Essa instalação termina antes de iniciar a
medição. A execução de relatório deve ser feita após o processo de benchmark,
fora da janela medida.
