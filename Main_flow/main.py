"""Run from Main_flow with python main.py."""
import argparse
from pathlib import Path

import yaml

if __package__:
    from .src.data_preparation import DataPreparation
    from .src.model_training import ModelTraining
else:
    from src.data_preparation import DataPreparation
    from src.model_training import ModelTraining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "src" / "config.yaml")
    path = parser.parse_args().config.resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    output = path.parent / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    prep = DataPreparation()
    train, validation, test = prep.prepare(path.parent / config["database"])
    for name, rows in zip(("Training", "Validation", "Test"), (train, validation, test)):
        print(f"{name}: {len(rows):,} deliveries, {rows.is_late.mean():.2%} late")
    trainer = ModelTraining(prep, config["training"])
    results = trainer.run(train, validation, test)
    for name in ("baseline_results", "tuning_results", "tuned_results"):
        results[name].to_csv(output / f"{name}.csv", index=False)
    print(results["tuned_results"].round(4).to_string(index=False))
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()

