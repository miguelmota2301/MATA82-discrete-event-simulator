from typing import List
from .models import ExecutionSlice, Job, Task


def plot_gantt(
    slices: List[ExecutionSlice],
    tasks: List[Task],
    jobs: List[Job],
    num_procs: int,
    horizon: float,
    title: str,
    output_path: str,
):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError as exc:
        raise RuntimeError("Instale matplotlib (pip install matplotlib) para gerar graficos.") from exc

    cmap = plt.get_cmap("tab10")
    task_colors = {t.id: cmap((t.id - 1) % 10) for t in tasks}

    fig, ax = plt.subplots(figsize=(11, 2.2 + 0.9 * num_procs))

    for sl in slices:
        duration = sl.end - sl.start
        if duration <= 1e-9:
            continue
        y_bottom = (num_procs - 1 - sl.proc_id) * 10 + 2
        ax.broken_barh(
            [(sl.start, duration)],
            (y_bottom, 6),
            facecolors=task_colors[sl.task_id],
            edgecolors="black",
            linewidth=0.8,
        )
        if duration >= horizon * 0.03:
            ax.text(
                sl.start + duration / 2.0,
                y_bottom + 3,
                f"τ{sl.task_id}",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )

    # Marca perdas de deadline no grafico
    for job in jobs:
        if job.missed_deadline and job.deadline <= horizon + 1e-9:
            ax.axvline(job.deadline, color="red", linestyle="--", linewidth=1.2, alpha=0.8)
            ax.text(
                job.deadline,
                num_procs * 10 + 0.3,
                f"Miss {job.label}",
                color="red",
                fontsize=8,
                ha="right",
                fontweight="bold",
            )

    yticks = [(num_procs - 1 - p) * 10 + 5 for p in range(num_procs)]
    ylabels = [f"CPU {p}" for p in range(num_procs)]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(0, horizon)
    ax.set_ylim(0, num_procs * 10 + 3)
    ax.set_xlabel("Tempo (u.t.)")
    ax.set_title(title)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    legend_handles = [
        mpatches.Patch(color=task_colors[t.id], label=f"τ{t.id} (C={t.c:g}, T={t.t:g}, D={t.d:g})")
        for t in tasks
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
        fontsize=8,
    )

    plt.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
