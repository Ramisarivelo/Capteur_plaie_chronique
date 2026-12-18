"""Points d'entrée pour l'étude locale et la classification expérimentale."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .artifact import MODEL, predict, save
from .data import RAW, prepare, read_table
from .model import evaluate
from .plots import figures


def train(source=RAW):
    data, audit = prepare(read_table(source))
    model, report, out = evaluate(data, audit)
    for folder in ("data/processed", "results/metrics", "outputs"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    save(model, report, data)
    data.to_csv("data/processed/mesures_controlees.csv", index=False)
    out.to_csv("outputs/validation.csv", index=False)
    figures(report)
    Path("results/metrics/evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    cli = argparse.ArgumentParser(description="Étude pédagogique des statuts observés")
    commands = cli.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--input", type=Path, default=RAW)
    batch = commands.add_parser("predict")
    batch.add_argument("--input", required=True, type=Path)
    batch.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    args = cli.parse_args()
    try:
        if args.command == "train":
            report = train(args.input)
            print(
                f"{report['selected']} | F1 macro sur la réserve {report['holdout']['f1_macro']:.4f}"
            )
            print(f"Pipeline local vérifié dans {MODEL}")
        else:
            if (
                args.output.suffix.lower() != ".csv"
                or args.input.resolve() == args.output.resolve()
            ):
                raise ValueError("Choisissez un CSV de sortie distinct de la source.")
            estimates = predict(read_table(args.input))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {"ligne": range(1, len(estimates) + 1), "statut_estime": estimates}
            ).to_csv(args.output, index=False)
            print(f"{len(estimates)} lignes classées. Usage pédagogique uniquement.")
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
