"""
Knowledge context for the LLM assistant.

Builds a plain-text "fact sheet" from the SAME files the dashboard uses
(metadata.json, reports/*.csv and the serialized .joblib models), so the
assistant answers with real project numbers instead of inventing them.

Sections: dataset and EDA, preprocessing, model benchmark, feature importance,
K-Means segments, current What-If scenario and Responsible AI notes.
"""

import pandas as pd
import streamlit as st

from src import app_helpers as helpers

TOP_FEATURES = 8


def _pct(value):
    """Format a 0-1 value as a percentage."""
    return f"{value:.1%}"


def _dataset_section(transactions, metadata, table):
    """Dataset dimensions, quality, target definition and numeric correlations."""
    quality, balance, window = (metadata["data_quality"], metadata["class_balance"],
                                metadata["window"])
    corr = (table[["Recency", "Frequency_log", "Monetary_log", "churn_risk_flag"]]
            .corr()["churn_risk_flag"].drop("churn_risk_flag").round(3))
    churn_by_region = (table.groupby("Region")["churn_risk_flag"].mean()
                       .sort_values(ascending=False).map(_pct))
    return "\n".join([
        "## 1. DATASET AND EDA",
        f"- Source: UrbanMart transactions, {quality['rows']:,} rows, "
        f"{transactions['CustomerID'].nunique():,} customers, {transactions.shape[1]} columns: "
        f"{', '.join(transactions.columns)}.",
        f"- Dates: {transactions['TransactionDate'].min():%Y-%m-%d} to "
        f"{transactions['TransactionDate'].max():%Y-%m-%d}. Total revenue: "
        f"{transactions['TransactionValue'].sum():,.0f} (local currency).",
        f"- Missing values: {quality['missing_values_total']}. Duplicate rows: "
        f"{quality['duplicate_rows']}. Duplicate TransactionIDs: "
        f"{quality['duplicate_transaction_ids']}.",
        f"- Target churn_risk_flag = 1 if the customer made NO purchase in the "
        f"{window['window_days']} days after {window['cutoff_date']} (until "
        f"{window['last_date']}). Features use only purchases before the cutoff (no leakage).",
        f"- Class balance: {balance['churn_positive']} churners of {balance['customers']} "
        f"customers = {balance['churn_rate']:.2%} (imbalanced).",
        f"- Pearson correlation with churn_risk_flag: {corr.to_dict()} (all weak).",
        f"- Churn rate by region: {churn_by_region.to_dict()}.",
    ])


def _preprocessing_section(metadata):
    """Feature engineering and scaling pipeline."""
    split = metadata["split"]
    return "\n".join([
        "## 2. PREPROCESSING",
        f"- Numeric features: {', '.join(metadata['numeric_features'])} "
        "(Frequency and Monetary log1p-transformed, median imputer + StandardScaler).",
        f"- Categorical features: {', '.join(metadata['categorical_features'])} "
        "(most-frequent imputer + one-hot encoding).",
        f"- Stratified train/test split: {split['train']} train / {split['test']} test "
        f"customers, random seed {metadata['random_seed']}. Preprocessor fitted on train only.",
        "- Logistic Regression and Decision Tree use class_weight='balanced'; MLR uses balanced "
        "sample weights; the ANN is "
        "trained on an oversampled training set (MLPClassifier has no class_weight).",
    ])


def _benchmark_section(metadata):
    """Test and train metrics for every model."""
    test = helpers.load_report("benchmark_metrics.csv").set_index("Model")
    train = helpers.load_report("benchmark_train_metrics.csv").set_index("Model")
    cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    lines = ["## 3. MULTI-MODEL BENCHMARK (held-out test set, 400 customers)"]
    for model, row in test.iterrows():
        metrics = ", ".join(f"{c} {helpers.format_metric(row[c])}" for c in cols)
        if pd.notna(row.get("Silhouette")):
            metrics += f", Silhouette {row['Silhouette']:.3f}"
        if model in train.index:
            metrics += f" | TRAIN ROC-AUC {train.loc[model, 'ROC-AUC']:.3f}"
        lines.append(f"- {model}: {metrics}")
    ann = metadata["ann"]
    lines += [
        f"- ANN architecture: MLP with hidden layers {ann['hidden_layers']}, "
        f"{ann['iterations']} iterations, final loss {ann['final_loss']}.",
        "- Decision Tree: max_depth=4, min_samples_leaf=20.",
        "- MLR (Linear Probability): multiple linear regression (OLS) on the 0/1 label, "
        "predictions clipped to [0, 1] and used as P(churn).",
        "- Interpretation: all classifiers are close to random (test ROC-AUC about 0.52-0.54). "
        "Logistic Regression and MLR tie for the best test ROC-AUC (0.538) and F1 (0.237); "
        "Logistic Regression is preferred because its probabilities are bounded by design. "
        "The ANN has the best accuracy "
        "but overfits (train ROC-AUC 0.91 vs test 0.53). In this synthetic dataset, past "
        "purchase behaviour barely predicts future inactivity once leakage is removed.",
    ]
    return "\n".join(lines)


def _importance_section(metadata):
    """Feature importance: Logistic coefficients and Decision Tree importances."""
    artifacts = helpers.load_artifacts()
    names = [n.split("__", 1)[1] for n in metadata["transformed_feature_names"]]
    coefs = pd.Series(artifacts["classifiers"]["Logistic Regression"].coef_[0], index=names)
    top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:TOP_FEATURES]
    tree = pd.Series(artifacts["classifiers"]["Decision Tree"].feature_importances_,
                     index=names).sort_values(ascending=False)
    tree = tree[tree > 0][:TOP_FEATURES]
    return "\n".join([
        "## 4. FEATURE IMPORTANCE",
        "- Logistic Regression coefficients on scaled/one-hot features (positive = raises "
        "churn probability): "
        + "; ".join(f"{k} {v:+.3f}" for k, v in top_coef.items()) + ".",
        "- Decision Tree impurity importances: "
        + "; ".join(f"{k} {v:.3f}" for k, v in tree.items()) + ".",
        "- The ANN has no built-in importances; its behaviour can be explored with the What-If "
        "sliders.",
    ])


def _segments_section(metadata):
    """K-Means RFM segments (Milestone 2)."""
    summary = helpers.load_report("segment_summary.csv")
    lines = [f"## 5. K-MEANS RFM SEGMENTS (k={metadata['kmeans']['k']}, "
             f"silhouette {metadata['kmeans']['silhouette']:.3f})"]
    for _, r in summary.iterrows():
        lines.append(f"- {r['Segment']}: {r['Customers']} customers "
                     f"({r['CustomerSharePct']:.1f}%), avg recency {r['AvgRecency']:.0f} days, "
                     f"avg frequency {r['AvgFrequency']:.1f}, avg spend {r['AvgMonetary']:,.0f}, "
                     f"revenue share {r['RevenueSharePct']:.1f}%. Action: {r['SuggestedAction']}.")
    return "\n".join(lines)


def _policy_section():
    """Voucher rules applied in the What-If tab."""
    return "\n".join([
        "## 6. OPERATIONAL VOUCHER POLICY (What-If tab)",
        "- P(churn) >= threshold: deploy re-engagement voucher; STRONG voucher (premium "
        "discount + personal outreach) if spend >= 75th percentile.",
        f"- threshold - {helpers.MIDDLE_BAND} <= P(churn) < threshold: watch list + soft "
        "reminder campaign.",
        "- Otherwise low risk: VIP voucher if segment is Champions, else regular communication.",
    ])


def _governance_section():
    """Responsible AI notes: limitations, bias and validation."""
    return "\n".join([
        "## 7. RESPONSIBLE AI AND LIMITATIONS",
        "- Validation: temporal target (no leakage), stratified hold-out test set, fixed seed, "
        "metrics reported on unseen customers; scikit-learn version checked at app start.",
        "- Limitations: synthetic dataset; weak predictive signal (ROC-AUC ~0.53); ANN "
        "overfitting; single 60-day window; class imbalance (13% churn).",
        "- Bias risks: CustomerGender and CustomerAgeGroup are model inputs, so vouchers could "
        "differ by demographic group; they should be audited or removed before production.",
        "- Use: decision support for the CRM team, not automatic decisions about customers.",
    ])


@st.cache_data(show_spinner=False)
def build_static_context():
    """All project facts that do not change while the app runs (cached)."""
    transactions = helpers.load_transactions()
    metadata = helpers.load_metadata()
    table = helpers.load_customer_table()
    return "\n\n".join([
        _dataset_section(transactions, metadata, table),
        _preprocessing_section(metadata),
        _benchmark_section(metadata),
        _importance_section(metadata),
        _segments_section(metadata),
        _policy_section(),
        _governance_section(),
    ])


def build_whatif_context():
    """Current What-If scenario read from st.session_state (recomputed every rerun)."""
    state = st.session_state
    if "wi_recency" not in state:
        return "## 8. CURRENT WHAT-IF SCENARIO\n- Not set yet (open the What-If tab)."
    table = helpers.load_customer_table()
    artifacts = helpers.load_artifacts()
    row = helpers.make_input_row(state["wi_recency"], state["wi_frequency"],
                                 state["wi_monetary"], state["wi_region"], state["wi_age"],
                                 state["wi_gender"], state["wi_category"])
    probability = helpers.predict_churn(artifacts, state["wi_model"], row)
    segment = helpers.predict_segment(artifacts, row)
    high_spend = table["Monetary"].quantile(helpers.HIGH_SPEND_QUANTILE)
    _, message = helpers.decide_policy(probability, state["wi_threshold"], segment,
                                       state["wi_monetary"], high_spend)
    return "\n".join([
        "## 8. CURRENT WHAT-IF SCENARIO (sliders in Tab 4)",
        f"- Inputs: Recency {state['wi_recency']} days, Frequency {state['wi_frequency']}, "
        f"Monetary {state['wi_monetary']:,}, Region {state['wi_region']}, Age "
        f"{state['wi_age']}, Gender {state['wi_gender']}, Category {state['wi_category']}.",
        f"- Model {state['wi_model']}, threshold {state['wi_threshold']:.2f}.",
        f"- Result: P(churn) = {probability:.3f}, K-Means segment = {segment}.",
        f"- Policy decision: {message}",
        f"- 75th percentile spend (strong voucher limit): {high_spend:,.0f}.",
    ])


def build_full_context():
    """Static facts + live What-If scenario, ready to send to the LLM."""
    return build_static_context() + "\n\n" + build_whatif_context()
