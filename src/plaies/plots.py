"""Cinq vues agrégées. Aucune ligne individuelle ni aucun identifiant."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .data import FEATURES, LABELS
from .model import REFERENCE

INK = "#172b48"
TEAL = "#087869"
BLUE = "#44619a"
MUTED = "#4e6778"
RUST = "#b3462e"
PAPER = "#faf9f6"
GRID = "#dce5e8"
COLORS = [RUST, TEAL, BLUE, "#8670a4"]


def canvas(title, subtitle, cols=1, margin=0.10):
    fig, axes = plt.subplots(1, cols, figsize=(13, 7.5), squeeze=False, facecolor=PAPER)
    fig.subplots_adjust(left=margin, right=0.94, bottom=0.17, top=0.75, wspace=0.26)
    fig.text(
        0.06,
        0.935,
        "CAPTEURS     /     PLAIES CHRONIQUES                                     ÉTUDE DE CLASSIFICATION",
        weight="bold",
        color=TEAL,
        size=10,
    )
    fig.text(0.06, 0.865, title, weight="bold", color=INK, size=22)
    fig.text(0.06, 0.813, subtitle, size=12, color=MUTED)
    for ax in axes[0]:
        ax.set_facecolor(PAPER)
        ax.tick_params(colors=INK, length=0, pad=8, labelsize=11)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.8)
    return fig, axes[0]


def save(fig, path, footer):
    fig.text(0.06, 0.05, footer, color=MUTED, size=10)
    fig.savefig(path, dpi=120, facecolor=PAPER)
    plt.close(fig)


def figures(report, folder=Path("results/figures")):
    folder.mkdir(exist_ok=True, parents=True)
    a, s = report["audit"], report["split"]
    fig, (ax, bx) = canvas(
        "Du fichier brut aux deux jeux de mesures",
        f"{a['raw_rows']} lignes reçues   /   {a['duplicates']} doublons retirés   /   {a['rows']} mesures   /   {a['groups']} identifiants",
        2,
        0.06,
    )
    counts = [a["classes"][key] for key in LABELS]
    ax.grid(False)
    ax.pie(
        counts,
        colors=COLORS,
        radius=0.87,
        startangle=90,
        wedgeprops={"width": 0.21, "edgecolor": PAPER, "linewidth": 3},
    )
    ax.text(0, 0.05, str(sum(counts)), ha="center", weight="bold", size=28, color=INK)
    ax.text(0, -0.17, "mesures", ha="center", color=MUTED)
    ax.set_title("Statuts renseignés", size=14, color=INK, weight="bold")
    ax.legend(
        [f"{label.capitalize()}  ·  {n}" for label, n in zip(LABELS, counts)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
        frameon=False,
        labelcolor=INK,
    )
    bx.grid(False)
    bx.set_axis_off()
    for i, (section, key, tint) in enumerate(
        [("Développement", "train", TEAL), ("Test réservé", "test", BLUE)]
    ):
        y = 0.85 - i * 0.45
        bx.text(0.02, y, section, color=INK, weight="bold", size=15)
        bx.text(
            0.02,
            y - 0.13,
            f"{s[key + '_groups']} identifiants  ·  {s[key + '_rows']} mesures",
            color=tint,
            weight="bold",
            size=18,
        )
        bx.add_patch(plt.Rectangle((0.02, y - 0.23), 0.92, 0.047, color=GRID))
        bx.add_patch(
            plt.Rectangle(
                (0.02, y - 0.23), 0.92 * s[key + "_groups"] / a["groups"], 0.047, color=tint
            )
        )
    save(
        fig,
        folder / "dashboard.png",
        "Les barres indiquent la part des identifiants. Aucun identifiant commun aux deux jeux.",
    )
    with Image.open(folder / "dashboard.png") as source:
        source.resize((728, 420), Image.Resampling.LANCZOS).save(folder / "dashboard-thumb.png")

    fig, (ax,) = canvas(
        "Qualité des données avant imputation",
        "Valeurs manquantes ou écartées par les contrôles, après dédoublonnage.",
        margin=0.23,
    )
    field_names = [
        "Âge",
        "Surface",
        "Température",
        "Humidité",
        "Douleur",
        "Jours d’évolution",
        "Phototype",
        "Exsudat",
        "Sexe",
        "Type de plaie",
        "Localisation",
    ]
    counts = sorted((a["missing_after_checks"][k], v) for k, v in zip(FEATURES, field_names))
    bars = ax.barh([v for _, v in counts], [n for n, _ in counts], height=0.63, color=BLUE)
    ax.set_xlim(0, max(1, counts[-1][0] * 1.24))
    ax.bar_label(
        bars,
        labels=[f"{n}  ({n / a['rows']:.1%})".replace(".", ",") for n, _ in counts],
        padding=6,
        color=INK,
    )
    save(
        fig,
        folder / "qualite.png",
        "L’imputation est apprise dans chaque pli, à partir de la seule partie entraînement.",
    )

    cv = report["cv"][::-1]
    fig, (ax,) = canvas(
        "Quel modèle retenir avant le test ?",
        "F1 macro moyen sur cinq plis par identifiant. Les traits représentent un écart-type entre les plis.",
        margin=0.25,
    )
    bars = ax.barh(
        [item["name"] for item in cv],
        [item["mean_f1_macro"] for item in cv],
        xerr=[item["std_f1_macro"] for item in cv],
        color=[
            TEAL
            if item["name"] == report["selected"]
            else RUST
            if item["name"] == REFERENCE
            else BLUE
            for item in cv
        ],
        height=0.56,
        ecolor=INK,
        capsize=4,
    )
    for i, item in enumerate(cv):
        ax.text(
            item["mean_f1_macro"] + item["std_f1_macro"] + 0.014,
            i,
            f"{item['mean_f1_macro']:.3f}".replace(".", ","),
            va="center",
            weight="bold",
            color=INK,
        )
    ax.set_xlim(0, max(row["mean_f1_macro"] + row["std_f1_macro"] for row in cv) + 0.10)
    save(
        fig,
        folder / "comparaison_modeles.png",
        f"Modèle retenu en vert  •  {report['selected']}  •  La référence majoritaire est recalculée dans chaque pli.",
    )

    fig, (ax,) = canvas(
        "Une ligne par statut observé",
        f"Matrice de confusion du modèle {report['selected']} sur les {s['test_rows']} mesures réservées. Les colonnes indiquent le statut estimé.",
    )
    matrix = np.array(report["confusion"])
    ax.set_position([0.21, 0.225, 0.62, 0.50])
    ax.grid(False)
    ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(range(4), LABELS)
    ax.set_yticks(range(4), LABELS)
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(n),
            va="center",
            ha="center",
            color="white" if n > 0.53 * matrix.max() else INK,
            weight="bold",
            size=16,
        )
        if i == j:
            ax.add_patch(
                plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, color=TEAL, lw=2)
            )
    save(
        fig,
        folder / "matrice_confusion.png",
        f"Les cases encadrées correspondent aux {matrix.trace()} mesures correctement classées sur {matrix.sum()}.",
    )

    fig, (ax,) = canvas(
        "Le résultat dépend de la métrique",
        f"Test sur {s['test_groups']} identifiants réservés. L’exactitude compte les réponses justes. Le F1 macro donne le même poids à chaque classe.",
        margin=0.19,
    )
    y = np.array([1.0, 0.0])
    for key, offset, label, color in [
        ("holdout", 0.16, report["selected"], TEAL),
        ("baseline", -0.16, REFERENCE, BLUE),
    ]:
        values = [report[key][metric] for metric in ("accuracy", "f1_macro")]
        b = ax.barh(y + offset, values, height=0.25, label=label, color=color)
        ax.bar_label(
            b,
            labels=[f"{v:.1%}".replace(".", ",") for v in values],
            padding=6,
            weight="bold",
            color=INK,
        )
    ax.set_yticks(y, ["Exactitude", "F1 macro"])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=12)
    save(
        fig,
        folder / "test_reference.png",
        "Le faible effectif du test limite l’interprétation des écarts. Ces résultats ne valident aucun usage clinique.",
    )
