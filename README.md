# Simulador de Eventos Discretos (DES) para Sistemas de Tempo Real

Simulador em Python que escalona conjuntos de tarefas periodicas de tempo real em 1 ou m processadores
usando **Global EDF** (Earliest Deadline First) e **Global RM** (Rate Monotonic).

## Caracteristicas
- **Salto estrito de evento em evento:** fila de prioridades (`heapq`); o relogio nunca para em instante sem evento
  (RELEASE, COMPLETION, verificacao de deadline e END). Eventos de conclusao cancelados por preempcao
  e verificacoes de deadline de jobs ja concluidos sao descartados antes de avancar o relogio.
  END encerra a simulacao exatamente no horizonte e contabiliza a execucao parcial dos jobs pendentes.
  Ex.: tarefa (C=1, T=1000) com horizonte 10^6 gera so 2001 saltos.
- **Uni e multiprocessador (m >= 1):** jobs em execucao mantem a CPU; jobs retomados preferem a ultima CPU usada
  (se livre), reduzindo migracoes.
- **Metricas:** perdas de deadline, preempcoes, migracoes, utilizacao por CPU, tempo medio de resposta
  (apenas jobs concluidos; `N/A` se nenhum concluiu) e contagem de saltos.
- **Gantt (matplotlib):** fatias contiguas sao fundidas; perdas de deadline marcadas em vermelho.

## Entrada (JSON)
```json
{"name": "...", "num_processors": 2, "horizon": 110,
 "tasks": [{"id": 1, "c": 2.0, "t": 10.0, "d": 10.0, "offset": 0.0}]}
```
`d` (opcional) padrao = `t`; `offset` padrao = 0; `horizon` (opcional) padrao = hiperperiodo.

## Execucao
```bash
pip install -r requirements.txt            # so necessario para --plot
python main.py data/mono_edf_vs_rm.json --plot --log
python main.py data/multi_dhall_effect.json --plot
python main.py data/multi_valid.json --plot
python main.py <cenario.json> --stop-on-miss   # para na 1a perda de deadline
python -m unittest discover tests
```

## Cenarios
| Arquivo | O que demonstra |
|---|---|
| `mono_edf_vs_rm.json` | m=1, (2,5) e (4,7), U=0,971: EDF escalona; RM perde J2,1 (R2 = 8 > 7). |
| `multi_valid.json` | m=2: Global EDF escalona e Global RM falha (o EDF depende do desempate por release em t=4). |
| `multi_dhall_effect.json` | m=2, (2,10), (2,10), (10,11), U=1,31 < 2: efeito Dhall, ambos falham. |

## Premissas e limitacoes
- Tarefas periodicas com WCET fixo; sem tarefas aperiodicas/esporadicas.
- Job que perde o deadline continua executando ate terminar (politica "continue").
- Hiperperiodo (horizonte padrao) ignora offsets e usa 5 x max(T) se houver periodos nao inteiros.
- Desempate: EDF por (deadline, release, id); RM por (T, id).
- Liberacoes sao consideradas em [0, horizonte); conclusoes e deadlines no horizonte sao processados.
- `event_jumps` conta instantes distintos processados, incluindo END; `events_processed` conta apenas
  eventos validos processados. Eventos simultaneos compartilham um unico salto.
- O relatorio distingue o horizonte solicitado do tempo efetivamente simulado (`simulated_until`).
  A utilizacao por CPU usa o tempo efetivamente simulado, inclusive com `--stop-on-miss`.
- O campo `schedulable` indica apenas ausencia de perdas no intervalo observado; a simulacao finita
  nao fornece, por si so, uma prova geral de escalonabilidade.
