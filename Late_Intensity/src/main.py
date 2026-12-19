"""Run the retrospective pre-assignment risk evaluation."""
import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from data_preparation import load_deliveries, prepare, split_by_booking
from model_training import RULE, fit_models, proxy_batch_metrics, ranking_metrics, risk_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "delivery.db")
    args = parser.parse_args()
    rows, audit = prepare(load_deliveries(args.data))
    splits, withheld = split_by_booking(rows)
    print(audit.to_string())
    print(f"Outcomes withheld at split boundaries: {withheld:,}")
    for name, frame in splits.items():
        print(f"{name}: {len(frame):,} rows, {frame['is_late'].mean():.2%} late")
    with threadpool_limits(limits=4):
        models = fit_models(splits["Train"])
        validation = splits["Validation"]
        validation_scores = risk_scores(validation, models)
        validation_metrics = ranking_metrics(validation, validation_scores)
        print("\nValidation\n" + validation_metrics.round(4).to_string())
        winner = validation_metrics.index[0]
        test = splits["Test"]
        selected_models = {winner: models[winner]} if winner != RULE else {}
        test_scores = risk_scores(test, selected_models)
        print(f"\nSelected on validation: {winner}")
        print("\nHeld-out test\n" + ranking_metrics(test, test_scores).round(4).to_string())
        print("\nProxy batch scenarios\n" + proxy_batch_metrics(test, test_scores).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

