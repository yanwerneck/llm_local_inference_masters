# Comparação de runtimes em configuração padrão

`scripts/p2_default_compare.py` roda llama.cpp, Ollama e vLLM em sequência sobre a mesma carga privada da confirmação P2. Não baixa nem copia pesos. É um comparativo de pilhas de serving em configuração padrão, não uma comparação isolada de kernels: threads, batching, cache/KV e contexto continuam sujeitos aos defaults de cada runtime.

## Preparação

É necessário ter uma campanha `formal-p2` completa com `manifest.json` e `prompts.json`, o mesmo GGUF local usado para criá-la, tokenizer local para vLLM GGUF, e os três runtimes instalados. O venv do benchmark precisa de `httpx` e `psutil` (psutil melhora a telemetria de host; os campos ausentes permanecem vazios). Pesos devem estar preparados antes da comparação. O executor verifica o SHA-256 do arquivo GGUF contra `preflight.model_sha256` do manifesto; requer `weights_prepared: true`; passa `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1` aos processos vLLM; e verifica a tag Ollama em `/api/tags` antes de enviar qualquer geração.

Copie [o exemplo de configuração](../../configs/p2-default-runtimes.example.json) para um arquivo privado, ajuste os caminhos e nomes locais e copie o SHA-256 do GGUF do manifesto P2 para `source_model_sha256` nas três entradas. Use `artifact_id` e, quando aplicável, `artifact_sha256` para descrever a representação consumida pelo runtime. Para Ollama, `local_model_tag` deve existir localmente. O manifesto do comparativo guarda o argv exato de launch, IDs/hashes de artefatos e versões consultadas, mas nunca grava os valores de variáveis indicadas por `api_key_env`.

Exemplo de execução:

```bash
python scripts/p2_default_compare.py \
  --campaign /caminho/privado/p2-llama \
  --runtimes /caminho/privado/runtimes.json \
  --output /caminho/privado/comparacao-defaults \
  --blocks 3 --gpu-index 0
```

O exemplo usa o mesmo GGUF para vLLM através de `--load-format gguf --quantization gguf` e um tokenizer local. Essa opção identifica o formato necessário para carregar o artefato e fica explícita no argv; não é uma sintonia de throughput. Se a versão/plugin instalado não aceitar GGUF, não substitua silenciosamente por pesos de outra quantização: registre esse runtime como não executável para esta carga e mantenha o bloco incompleto.

## Carga, ordem e validade

O comparador aceita somente a campanha formal completa, não o smoke técnico. Lê os prompts de confirmação fixos, confere todos os hashes contra `confirmation_prompt_hashes` e usa o mesmo texto e o mesmo teto de geração (`max_new_tokens` do P2) para os três runtimes. A entrada continua sendo um user message fixo. O cliente envia somente os campos comuns: streaming, usage, `temperature=0`, `top_p=1` e `max_tokens`. Não envia `cache_prompt`, `timings_per_token` nem outros campos específicos de llama.cpp aos runtimes. EOS é natural; o número observado de tokens de saída pode ser menor que o teto.

São necessários ao menos três blocos. A agenda gira a ordem dos runtimes de modo que cada um ocupe cada posição uma vez por trio de blocos. Para cada combinação bloco/runtime, o processo é iniciado, passa por health check, recebe uma primeira resposta fixa de 16 tokens, depois um warmup comum de 8 tokens e, por fim, os três prompts daquele bloco. Os dois estágios iniciais têm arquivos e amostras de telemetria próprios e não entram nas estatísticas de throughput. O processo é encerrado antes de iniciar o próximo runtime. A porta local é checada por conexão antes de iniciar, para não atribuir respostas de um servidor preexistente ao launch medido. Um `--gpu-index` seleciona o device para `CUDA_VISIBLE_DEVICES` e para as leituras do `nvidia-smi`; isso não força offload ou configuração do runtime.

O manifesto diferencia `schedule_finished` (cada linha programada tem uma tentativa), `workload_match` (hashes de prompt/request e contagens de tokens de entrada coincidem com a referência P2) e `complete` (agenda e carga conferidas, todas as medições válidas e ambos os estágios iniciais válidos). Uma requisição inválida não é transformada em zero nem omitida. Erros de contexto padrão, falha de startup, falta de usage, stream sem `[DONE]` ou estágio inicial falho ficam nos JSONL e reduzem cobertura; o CLI termina com código diferente de zero se a comparação não estiver completa.

As contagens de tokens do prompt são reportadas por runtime e confrontadas com `prompt_tokens` da confirmação P2, não presumidas idênticas: tokenizer e chat template podem adicionar tokens diferentes ao mesmo texto. O conteúdo calibrado em tokens usa o tokenizer llama.cpp registrado pela campanha P2; `usage.prompt_tokens` de cada servidor inclui o template efetivo. Divergência é marcada `requires_review`, tira `workload_match` e impede pareamento estrito automático, embora a linha válida continue nas estatísticas descritivas daquele runtime. Se o default de contexto não comportar 4096 tokens de conteúdo mais template e teto de saída, a linha falha e isso aparece em `errors`/`coverage`; o comparador não aumenta o contexto silenciosamente.

O primeiro passe é `--mode defaults`: cada runtime conserva seu contexto padrão. Se o contexto de algum deles não comportar a carga, registre esse passe como incompleto. Rode então uma campanha suplementar separada com `--mode common-context-8192` e uma nova pasta de saída; nela, os três servidores recebem contexto 8192 explicitamente. Não junte os dois modos no mesmo resumo. Contexto lógico, tamanho de KV e memória GPU física não são equivalentes, e este runner não infere KV alocado a partir de tokens.

## Métricas e arquivos privados

- TTFT: início monotônico do request HTTP até o primeiro evento SSE com conteúdo não vazio.
- E2E: início do request até observar `data: [DONE]`.
- Decode tokens/s: `(N − 1) / (t_último_evento − t_primeiro_evento)` para `N > 1` e timestamps distintos. Eventos podem agrupar vários tokens; se só houver um fragmento ou timestamps iguais, decode fica indisponível.
- Efetiva tokens/s: `N / E2E`, com `N` igual a `usage.completion_tokens` observado. EOS antecipado reduz o numerador; `output_at_token_cap` sinaliza saída que chegou ao teto, sem alegar se EOS ou o cap encerrou exatamente naquele ponto.
- `prompt_tokens` e `completion_tokens` são resumidos por runtime/contexto para mostrar divergências de template, truncamento/erro de contexto e comprimentos de saída. `output_at_token_cap` sinaliza respostas que chegaram ao teto; EOS natural antecipado continua válido, mas diferenças de comprimento impedem comparação estrita de E2E/decode/efetiva.

`requests.jsonl` inclui sucessos e falhas; `first-response.jsonl`, `warmup.jsonl`, `events.jsonl`, `summary.json`, `manifest.json`, logs de launch e `telemetry/telemetry.csv` ficam na pasta local de saída. A pasta recebe permissões restritas. O resumo traz cobertura, erros, distribuição das métricas e diferenças pareadas por bloco/contexto. Se os comprimentos de saída diferirem, TTFT pareado ainda é reportado quando as entradas coincidem; deltas E2E/decode/efetiva ficam indisponíveis para esse par e ele é marcado para revisão. Telemetria amostra startup, primeira resposta, warmup e cada requisição, com CPU/cgroup, memória/swap/faults/I/O do host, GPU física selecionada (uso, memória, potência, temperatura, clocks e driver) quando disponíveis. Ausência de sensor não é zero.

## Limites da interpretação

Os defaults não são configurações equivalentes entre runtimes. Contexto/KV, batching, threads e políticas de memória variam por produto/versão; a saída `runtime_versions` e o argv de launch são parte do registro. Ollama seleciona tamanho de contexto padrão a partir de memória/versão; vLLM determina limites e reserva de GPU pelos próprios defaults; llama.cpp pode ajustar layers/contexto automaticamente. Confira as notas primárias atuais: [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [Ollama context length](https://github.com/ollama/ollama/blob/main/docs/context-length.mdx) e [vLLM serve CLI](https://docs.vllm.ai/en/latest/cli/serve/).

Mesmo com o mesmo GGUF como fonte, o vLLM GGUF, o pacote/import do Ollama e a execução llama.cpp podem ter representações e caminhos internos diferentes. A comparação fala do resultado observado dessas pilhas, com source SHA-256 conferido e hashes de artifact reportados; diferenças de backend, parser/template, tokenizer efetivo, contexto, cache/KV, geração antecipada e offload impedem atribuir todo delta somente à implementação do runtime. Os tempos são timestamps de eventos HTTP observados no cliente, não medições internas de kernel.

Não publique a configuração privada, prompts, logs, manifests ou resultados. Não há etapa de commit nem geração de resultados acadêmicos neste runner.
