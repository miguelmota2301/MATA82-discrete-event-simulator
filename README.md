# Simulador de Eventos Discretos (DES) para Sistemas de Tempo Real

Simulador em Python orientado a eventos discretos que escalona conjuntos de tarefas periódicas de tempo real em $1$ ou $m$ processadores utilizando **Global EDF** (*Earliest Deadline First*) e **Global RM** (*Rate Monotonic*).

## Características
- **Salto estrito de evento em evento:** Utiliza fila de prioridades (`heapq`) sem avançar o relógio em instantes ociosos.
- **Suporte Uni e Multiprocessador ($m \ge 1$):** Preserva afinidade de núcleo para evitar migrações desnecessárias.
- **Métricas detalhadas:** Perdas de *deadline*, preempções, migrações, utilização por núcleo e contagem de saltos de eventos.
- **Visualização:** Geração de diagrama de Gantt com marcadores de *release* e *deadline* (requer `matplotlib`).

## Como executar
```bash
# Executar caso padrão (EDF vs RM em monoprocessador)
python main.py data/mono_edf_vs_rm.json --plot

# Executar efeito Dhall em 2 processadores
python main.py data/multi_dhall_effect.json --plot

# Executar caso escalonável em 2 processadores
python main.py data/multi_valid.json --plot

# Rodar testes automatizados
python -m unittest discover tests
```
