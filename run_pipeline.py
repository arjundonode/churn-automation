import logging
import sys

from src import config, data, model, monitor


def setup_logging():
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(config.OUTPUT_DIR / "pipeline.log")],
        force=True,
    )
    return logging.getLogger("pipeline")


def customers_to_score(labelled):
    files = sorted(config.INCOMING_DIR.glob("*.csv"), key=lambda f: f.name)
    if files:
        raw = data.load_raw(files[-1])
        data.validate(raw, need_target=False)
        return data.clean(raw), files[-1].name
    return labelled[labelled[config.TARGET] == 0], "current customers"


def main():
    log = setup_logging()
    raw = data.load_raw()
    data.validate(raw)
    df = data.clean(raw)
    train, test = data.split(df)

    name, candidate, _ = model.train_best(train)
    champion, decision = model.promote(name, candidate, train, test)
    metrics = model.evaluate(champion["model"], test)

    batch, source = customers_to_score(df)
    drifted = monitor.drift_report(champion["reference"], batch)

    result = batch[[config.ID_COL, "Contract", "tenure", "MonthlyCharges"]].copy()
    result["churn_probability"] = champion["model"].predict_proba(
        batch[config.FEATURES])[:, 1].round(3)
    result = result.sort_values("churn_probability", ascending=False)
    call_list = result.head(max(1, int(len(result) * config.CONTACT_FRACTION)))
    call_list.to_csv(config.OUTPUT_DIR / "call_list.csv", index=False)

    report = f"""# Churn pipeline report

Model: {champion['name']}
This run: {decision}
ROC-AUC: {metrics['auc']:.3f}
Leavers reached: {metrics['recall_top']:.0%}
Source: {source}
Customers scored: {len(result)}
On call list: {len(call_list)}
Drifted columns: {', '.join(drifted) or 'none'}
"""
    (config.OUTPUT_DIR / "report.md").write_text(report)
    log.info("Done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger("pipeline").exception("Pipeline failed")
        sys.exit(1)
