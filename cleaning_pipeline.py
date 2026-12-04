"""Reusable data cleaning pipeline for mobile-money agent transactions."""

import numpy as np
import pandas as pd


def clean_agent_data(txns: pd.DataFrame, agents: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Audit, clean, flag, and enrich mobile-money agent transaction records.

    Parameters
    ----------
    txns : pd.DataFrame
        Raw transaction extract containing txn_id, agent_id, txn_type, amount, txn_date.
    agents : pd.DataFrame
        Agent master register containing agent_id, county, onboarded.

    Returns
    -------
    tuple[pd.DataFrame, list[dict]]
        (clean_df, log) where clean_df is the cleaned and merged DataFrame
        and log records every step and row count change.
    """
    df = txns.copy()
    log = []

    raw_rows = len(df)
    log.append({"step": "Initial load", "rows_before": raw_rows, "rows_after": raw_rows, "details": "Loaded raw transactions"})

    # 1. Uniqueness: remove duplicate txn_id rows
    before = len(df)
    dup_count = int(df.duplicated(subset=["txn_id"]).sum())
    df = df.drop_duplicates(subset=["txn_id"], keep="first").reset_index(drop=True)
    log.append({
        "step": "Remove duplicate transactions",
        "rows_before": before,
        "rows_after": len(df),
        "details": f"Removed {dup_count} duplicate rows based on txn_id.",
    })

    # 2. Consistency: standardise txn_type to 'Deposit' and 'Withdrawal'
    before = len(df)
    missing_type = int(df["txn_type"].isna().sum())
    df["txn_type"] = df["txn_type"].fillna("Unknown").astype(str).str.strip().str.title()
    valid_types = {"Deposit", "Withdrawal"}
    invalid_type_count = int((~df["txn_type"].isin(valid_types)).sum())
    df = df[df["txn_type"].isin(valid_types)].reset_index(drop=True)
    log.append({
        "step": "Standardise txn_type",
        "rows_before": before,
        "rows_after": len(df),
        "details": f"Standardised case/whitespace; checked isna() ({missing_type}) and dropped {invalid_type_count} invalid rows.",
    })

    # 3. Validity & Types: parse txn_date to ISO YYYY-MM-DD
    before = len(df)
    slash_dates = int(df["txn_date"].astype(str).str.contains("/", na=False).sum())
    parsed_dates = pd.to_datetime(df["txn_date"].astype(str).str.strip(), format="mixed", errors="coerce")
    df["txn_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    log.append({
        "step": "Standardise txn_date",
        "rows_before": before,
        "rows_after": len(df),
        "details": f"Converted {slash_dates} slash-formatted dates to ISO YYYY-MM-DD.",
    })

    # 4. Completeness & Numeric Conversion: impute missing/N/A amounts with median
    before = len(df)
    numeric_amount = pd.to_numeric(df["amount"], errors="coerce")
    df["amount_imputed"] = numeric_amount.isna()
    imputed_count = int(df["amount_imputed"].sum())
    median_amount = float(numeric_amount.median())
    df["amount"] = numeric_amount.fillna(median_amount).round(2)
    log.append({
        "step": "Convert and impute amount",
        "rows_before": before,
        "rows_after": len(df),
        "details": f"Converted amount to numeric; imputed {imputed_count} missing/N/A rows with median KES {median_amount:,.2f}.",
    })

    # 5. Outliers: flag via IQR rule
    before = len(df)
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df["is_outlier"] = (df["amount"] < lower_bound) | (df["amount"] > upper_bound)
    outlier_count = int(df["is_outlier"].sum())
    log.append({
        "step": "Flag IQR outliers",
        "rows_before": before,
        "rows_after": len(df),
        "details": f"Flagged {outlier_count} IQR outliers (upper threshold KES {upper_bound:,.2f}); retained for review.",
    })

    # 6. Merge with agent register
    before = len(df)
    agents_clean = agents.copy()
    agents_clean["agent_id"] = agents_clean["agent_id"].astype(str).str.strip()
    df["agent_id"] = df["agent_id"].astype(str).str.strip()

    df = df.merge(agents_clean[["agent_id", "county", "onboarded"]], on="agent_id", how="left")
    unknown_agents = int(df["county"].isna().sum())
    df["county"] = df["county"].fillna("Unknown")
    df["onboarded"] = df["onboarded"].fillna("Unknown")
    log.append({
        "step": "Left join with agent register",
        "rows_before": before,
        "rows_after": len(df),
        "details": f"Left-merged on agent_id; labeled {unknown_agents} unknown-agent rows as 'Unknown'.",
    })

    return df, log
