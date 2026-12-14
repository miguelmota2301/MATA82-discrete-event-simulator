import argparse
import json
import os
from src.engine import DiscreteEventSimulator
from src.models import Task
from src.schedulers import GlobalEDF, GlobalRM
from src.visualizer import plot_gantt


def load_scenario(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    tasks = [
        Task(
            id=item["id"],
            c=float(item["c"]),
            t=float(item["t"]),
            d=float(item["d"]) if item.get("d") is not None else None,
            offset=float(item.get("offset", 0.0)),
        )
        for item in data["tasks"]
    ]
    return (
        data.get("name", os.path.basename(filepath)),
        int(data["num_processors"]),
        data.get("horizon"),
        tasks,
    )


def print_report(report, event_log, show_log: bool):
    status = "SEM PERDAS NO INTERVALO SIMULADO" if report.schedulable else f"FALHOU ({report.deadline_misses} perdas)"
    print(f"\n{'=' * 62}")
    print(f"Algoritmo: {report.algorithm} | CPUs: {report.num_processors} | Status: {status}")
    print(f"Utilizacao Total: {report.total_utilization} | Horizonte: {report.horizon:g} u.t.")
    print(f"Tempo efetivamente simulado: {report.simulated_until:g} u.t.")
    print(f"Saltos de Evento: {report.event_jumps} (eventos processados: {report.events_processed})")
    print(f"Preempcoes: {report.preemptions} | Migracoes: {report.migrations}")
    print(f"Utilizacao por CPU: {report.proc_utilization}")
    resp = {tid: ("N/A" if v is None else v) for tid, v in report.avg_response_time.items()}
    print(f"Tempo Medio de Resposta por Tarefa (jobs concluidos): {resp}")
    if report.missed_jobs:
        print(f"Jobs que perderam deadline: {', '.join(report.missed_jobs)}")
    if show_log:
        print("-" * 62)
        for line in event_log:
            print(" ", line)


def main():
    parser = argparse.ArgumentParser(description="Simulador DES de Escalonamento em Tempo Real")
    parser.add_argument("scenario", help="Caminho para o arquivo JSON do cenario")
    parser.add_argument("--plot", action="store_true", help="Salva graficos de Gantt em PNG")
    parser.add_argument("--stop-on-miss", action="store_true", help="Interrompe a simulacao na primeira perda de deadline")
    parser.add_argument("--log", action="store_true", help="Exibe o log cronologico de eventos")
    args = parser.parse_args()

    name, num_procs, horizon, tasks = load_scenario(args.scenario)
    print(f"Cenario: {name}")

    for scheduler in (GlobalEDF(), GlobalRM()):
        sim = DiscreteEventSimulator(tasks, num_procs, scheduler, horizon=horizon, stop_on_miss=args.stop_on_miss)
        report = sim.run()
        print_report(report, sim.event_log, show_log=args.log)

        if args.plot:
            base = os.path.splitext(os.path.basename(args.scenario))[0]
            alg_slug = scheduler.name.lower().replace(" ", "_")
            out_png = f"gantt_{base}_{alg_slug}.png"
            plot_gantt(
                sim.slices,
                tasks,
                sim.all_jobs,
                num_procs,
                report.simulated_until,
                f"{name} — {scheduler.name}",
                out_png,
            )
            print(f"Grafico salvo em: {out_png}")


if __name__ == "__main__":
    main()
