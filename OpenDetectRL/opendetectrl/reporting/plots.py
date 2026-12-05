"""可选绘图：不修改已有分数、概率或阈值。"""

from pathlib import Path


def plot_report(report, output_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError("绘图需要 report extra 中的 matplotlib") from error
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (name, result) in enumerate(report.get("results", {}).items()):
        overall = result.get("overall", {})
        curves = overall.get("curves", {})
        for kind, x, y in (("roc", "fpr", "tpr"), ("pr", "recall", "precision")):
            curve = curves.get(kind)
            if not curve:
                continue
            fig, ax = plt.subplots()
            ax.plot(curve[x], curve[y], label=name)
            ax.set(xlabel=x, ylabel=y, title=kind.upper())
            ax.legend()
            path = root / f"{index}_{kind}.png"
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            paths.append(str(path))
        probability = overall.get("probability", {})
        if probability:
            for kind in ("reliability", "risk_coverage"):
                fig, ax = plt.subplots()
                if kind == "reliability":
                    points = [p for p in probability[kind] if p["n"]]
                    ax.plot(
                        [p["mean_probability"] for p in points],
                        [p["ai_frequency"] for p in points],
                        "o-",
                    )
                    ax.plot([0, 1], [0, 1], "--")
                else:
                    ax.plot(probability[kind]["coverage"], probability[kind]["risk"])
                ax.set_title(name + " " + kind)
                path = root / f"{index}_{kind}.png"
                fig.savefig(path, bbox_inches="tight")
                plt.close(fig)
                paths.append(str(path))
    attack_names = sorted(
        {a for r in report.get("results", {}).values() for a in r.get("attacks", {})}
    )
    if attack_names:
        import numpy as np

        names = list(report["results"])
        values = np.full((len(names), len(attack_names)), np.nan)
        for i, name in enumerate(names):
            for j, attack in enumerate(attack_names):
                cell = report["results"][name].get("attacks", {}).get(attack, {})
                value = cell.get("auroc_drop")
                if value is not None:
                    values[i, j] = value
        fig, ax = plt.subplots()
        image = ax.imshow(values, aspect="auto", cmap="coolwarm")
        ax.set_xticks(range(len(attack_names)), attack_names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_title("Paired AUROC drop")
        fig.colorbar(image)
        path = root / "robustness.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))
    return paths
