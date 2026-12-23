"""Train, choose a model on validation data, then report on test data."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

import fraud

ROOT = Path(__file__).parent


def run(df, out=ROOT / "reports"):
    train, val, test = fraud.time_split(df)
    Xtr, Xv, Xte = map(fraud.features, (train, val, test))
    yv, yte = val.Class.to_numpy(), test.Class.to_numpy()
    rows, saved = [], {}
    for name, model in fraud.build_models(train.Class).items():
        print(f"Training {name}...")
        if name.startswith("Isolation"):
            model.fit(Xtr)  # unsupervised: never sees labels
        else:
            model.fit(Xtr, train.Class)
        sv, st = fraud.score(model, Xv), fraud.score(model, Xte)
        t = fraud.best_threshold(yv, sv, val.Amount.to_numpy())
        low, high = fraud.bootstrap_ci(yte, st)
        m = fraud.metrics(yte, st, test.Amount.to_numpy(), t)
        rows.append({"Model": name,
                     "Val PR AUC": fraud.metrics(yv, sv, val.Amount.to_numpy(), t)["PR AUC"],
                     **m, "PR AUC low": low, "PR AUC high": high})
        saved[name] = {"model": model, "threshold": t, "scores": st}
    table = pd.DataFrame(rows).sort_values("Val PR AUC", ascending=False)
    best = table.iloc[0].Model
    imp = permutation_importance(saved[best]["model"], Xv, yv, scoring="average_precision",
                                 n_repeats=3, random_state=fraud.SEED) \
        if not best.startswith("Isolation") else None
    out.mkdir(exist_ok=True)
    table.to_csv(out / "results.csv", index=False)
    joblib.dump({"models": saved, "best": best, "table": table, "test": test.reset_index(drop=True),
                 "importance": None if imp is None else
                 pd.Series(imp.importances_mean, index=Xv.columns).sort_values(ascending=False)},
                out / "bundle.joblib")
    return table, best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="CSV with Time, Amount, Class and numeric features")
    args = parser.parse_args()
    data = pd.read_csv(args.csv) if args.csv else fraud.synthetic_data()
    table, best = run(data)
    print(table.to_string(index=False, float_format="%.3f"))
    print(f"\nChosen on validation data: {best}")
