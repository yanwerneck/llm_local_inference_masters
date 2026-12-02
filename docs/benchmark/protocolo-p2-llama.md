# Campanha P2 de latência e gargalo I/O — llama.cpp

Esta campanha executa `llama-server` local em uma única máquina, com uma requisição por vez. O processo gerenciado pelo executor é sempre o servidor que será medido. A campanha não baixa pesos, não troca de modelo e recusa iniciar se a porta já estiver ocupada ou se a pasta de saída não estiver vazia.

## Preparação e execução

Prepare antes o executável `llama-server`, o ambiente Python com `httpx` e `p2_meter.py`, e o GGUF no SSD. A etapa P2 apenas valida esses caminhos; não use `prepare-llama`, que pode baixar artefatos se estiverem ausentes.

```bash
make check-p2-llama MODEL_SIZE=7B PREPARE_OFFLINE=1
make bench-p2-llama MODEL_SIZE=7B P2_OUTPUT_DIR=results/p2-llama
```

O alvo cria uma pasta nova com manifesto inicial, hashes do modelo e binário, versão do llama.cpp, chamadas JSONL, logs de cada partida, prompts calibrados e telemetria. Se ocorrer falha, os dados já gravados ficam no diretório e `complete` permanece `false`. Não reutilize o diretório: escolha outro nome para a próxima execução.

Variáveis principais: `P2_CONTEXT` (8192), `P2_MAX_TOKENS` (128), `P2_INITIAL_LAYERS` (999 significa todas as camadas), `P2_TOTAL_LAYERS` (opcional; o executor lê `*.block_count` diretamente do GGUF), `P2_PORT`, `P2_URL`, `P2_GPU_INDEX`, `P2_TELEMETRY_INTERVAL`, `P2_OUTPUT_DIR` e `LLAMA_EXTRA_ARGS`. Flags de `LLAMA_EXTRA_ARGS` que alterem parâmetros sob estudo são recusadas. A porta e o host de `P2_URL` devem coincidir com os do processo lançado.

A campanha formal exige uma GPU NVIDIA encontrada por `nvidia-smi`, seleção explícita quando mais de uma estiver disponível e verificação no log do processo de backend CUDA e camadas offloadadas. `P2_GPU_INDEX` seleciona o dispositivo e o executor limita `CUDA_VISIBLE_DEVICES` ao dispositivo escolhido, que aparece como `CUDA0` dentro do processo; o servidor recebe `--device CUDA0` explicitamente. O nível de log 4 retém informação de device, offload e buffers CUDA para auditoria. Uma configuração candidata sem offload suficiente vira tentativa inválida; falha do baseline ou da configuração selecionada interrompe a campanha. `--no-require-gpu` só pode ser usado junto com `--smoke`, marcado como validação técnica sem resultado acadêmico. Builds de llama.cpp que mudem o formato do log de offload podem exigir ajuste explícito no validador; readiness HTTP por si só não prova uso da GPU.

## Protocolo

1. O preflight valida modelo e servidor locais, arquivo GGUF, hash, camada do modelo, disponibilidade de `nvidia-smi` quando `REQUIRE_GPU=1`, e porta livre. O servidor de baseline sobe; com ele ativo, o endpoint `/tokenize` calibra conteúdo com exatamente 128, 1024 e 4096 tokens. O template de conversa do servidor pode acrescentar tokens, registrados por `prompt_token_delta_template_usage` usando o `usage.prompt_tokens` real.
2. Registra-se separadamente partida/prontidão, primeira resposta, aquecimento (uma entrada em cada comprimento) e operação posterior. Cada configuração nova repete partida, primeira resposta e aquecimento dos três comprimentos.
3. O tuning é sequencial e OFAT. A ordem de fatores é camadas no GPU (metade/máximo), threads de CPU disponíveis (metade/todos), batch (256/512), ubatch (128/256) e Flash Attention (off/on). O limite de threads é o menor entre CPUs permitidas por afinidade e o piso da cota CPU do cgroup, com mínimo de uma thread; sem cota finita, usa-se a afinidade. O manifesto registra afinidade, quota e limite efetivo. `-t` e `-tb` recebem o mesmo valor, registrado como `P2_EFFECTIVE_THREADS` no log de partida. Para cada fator, a configuração corrente e alternativas são comparadas em três blocos pareados com ordem AB/BA/AB. A escolha só é aplicada ao próximo fator, depois de calcular medianas por contexto.
4. Uma configuração tem cobertura completa quando seus três blocos produzem uma resposta válida para cada contexto. A qualificação usa a mediana das três repetições em 1024 tokens: decode de pelo menos 20 tokens/s e TTFT de no máximo 1 s. Entre qualificadas vence a menor mediana de TTFT; em empate mantém-se a corrente. Se nenhuma qualifica, escolhe-se a configuração completa com maior mediana de decode em 1024 tokens; em empate mantém-se a corrente. Se não houver configuração completa, mantém-se a corrente.
5. A confirmação compara baseline A e configuração final B em dez blocos. Cada bloco contém 128/1024/4096 tokens e usa as mesmas três mensagens em A e B; as mensagens são disjuntas das de tuning. A ordem é AB nos blocos ímpares e BA nos pares. São 60 chamadas medidas, além de primeira resposta e aquecimentos, sempre com uma chamada de cada vez.

Todas as requisições — primeira resposta, aquecimento, tuning e confirmação — usam o mesmo cliente HTTPX SSE de `p2_meter.measure`, uma chamada por vez. Os três comprimentos de cada bloco são processados serialmente e cada chamada recebe sua própria amostra de telemetria. O cliente pede `cache_prompt=false` e `timings_per_token=true`. TTFT é envio HTTP → primeiro evento SSE com conteúdo; decode tokens/s é `(N−1)/(t_último_evento−t_primeiro_evento)`; efetiva é `N/latência_ponta_a_ponta`. Os eventos de conteúdo podem conter mais de um token; por isso os tempos são observações do cliente, não timestamps de kernel. Se o servidor não fornecer `timings` nativos, não se inventa uma medida de prefill/decode. `prompt_tokens`, `completion_tokens` e `usage` ausentes nunca viram zero: a requisição é inválida.

## Telemetria e leitura dos resultados

`telemetry.csv` amostra a fase, CPU e contadores de swap/fault/I/O do host. Em NVIDIA, registra utilização, memória alocada em MiB, potência, temperatura e clocks reportados por `nvidia-smi`. No macOS, registra contadores disponíveis de `vm_stat`, memória/swap do host via `psutil` e utilização/allocations expostas por `IOAccelerator` (`ioreg`). As allocations Apple são memória de sistema compartilhada, não VRAM dedicada. Campos indisponíveis ficam vazios, nunca zero. A amostragem é aproximadamente uma vez por segundo e pode não capturar picos menores que o intervalo. O manifesto registra equipamento, CPUs permitidas, driver/clocks disponíveis e caminhos de `nsys`, `ncu`, `nvprof` e `powermetrics`; a campanha não executa perfiladores, pois eles alteram a carga.

Arquivos principais:

- `manifest.json`: ambiente, critérios, fatores, hashes de prompts/modelo/binário, configuração escolhida e estado de conclusão.
- `first-response.jsonl`, `warmup.jsonl`, `diagnostics.jsonl`, `tuning.jsonl`, `confirmation.jsonl`: chamadas por fase, incluindo inválidas.
- `startup.jsonl`: duração da prontidão e falhas de partida por configuração.
- `telemetry.csv`: séries do host e GPU disponíveis.
- `llama-server-*.log`: inicialização e diagnóstico de cada configuração.
- `demo-summary.json`: resumo da confirmação.

Para executar a demonstração ao vivo A/B usando o manifesto concluído:

```bash
make demo-p2-llama P2_OUTPUT_DIR=results/p2-llama
```

Ela inicia baseline e configuração escolhida em sequência, com o mesmo prompt de 1024 tokens, mostra as respostas e métricas, e grava `live-demo.json`. Não é uma nova amostra da confirmação.

### Validação técnica reduzida

`make smoke-p2-llama` usa uma repetição de tuning, dois blocos de confirmação e 16 tokens de saída para testar integração local. O manifesto marca `campaign_type=technical-smoke-validation-only`, `reduced_smoke=true` e `academic_result=false`. Esses dados não podem ser usados como resultado da campanha formal nem combinados com ela.
