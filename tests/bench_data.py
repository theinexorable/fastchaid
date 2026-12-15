"""Synthetic retail loan data for the benchmarks (design record, section 12).

Every value is randomly generated (seed 20261209); no real person or bank data.
Basel II retail framing: target ``default_12m`` (90+ days past due within 12
months), ``lgd_pct`` (loss given default) and, added for build step 11, the
harder regression target ``risk_score`` (the default model's linear predictor
plus noise), drawn from its own random stream so the other columns are the
same as in section 12's baseline.
"""

import numpy as np
import pandas as pd

NOMINAL = ["country", "channel", "product_type", "exposure_class", "collateral_type",
           "employment_type", "residential_status"]
ORDINAL = ["internal_rating_grade", "dependants", "existing_loans", "max_dpd_24m", "term_months"]
TARGETS = ["default_12m", "lgd_pct", "risk_score"]
DROP = ["application_id", "application_date"] + TARGETS


def make_loans(N=500_000, seed=20261209):
    rng = np.random.default_rng(seed)

    # --- application ---------------------------------------------------------------
    app_date = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, N), unit="D")
    country = rng.choice(["DE", "FR", "IT", "ES", "NL", "BE", "AT", "PL", "PT", "BG", "RO", "IE"], N,
                         p=[.18, .15, .13, .11, .07, .05, .04, .09, .05, .04, .05, .04])
    channel = rng.choice(["branch", "online", "broker"], N, p=[.42, .43, .15])
    product = rng.choice(["mortgage", "consumer_loan", "auto_loan", "credit_card", "overdraft"], N,
                         p=[.22, .30, .16, .22, .10])
    exposure_class = np.select(
        [product == "mortgage", np.isin(product, ["credit_card", "overdraft"])],
        ["retail_mortgage", "qualifying_revolving"], "other_retail")

    # --- applicant -----------------------------------------------------------------
    age = np.clip(rng.normal(42, 12, N), 18, 80).round().astype(int)
    employment = np.where(age >= 66, "retired", rng.choice(
        ["permanent", "temporary", "self_employed", "unemployed"], N, p=[.68, .14, .13, .05]))
    emp_years = np.where(np.isin(employment, ["retired", "unemployed"]), 0,
                         np.minimum(rng.gamma(2.0, 3.5, N), age - 18)).round(1)
    base_income = {"permanent": 42000, "temporary": 29000, "self_employed": 47000,
                   "retired": 24000, "unemployed": 11000}
    income = (np.vectorize(base_income.get)(employment) * rng.lognormal(0, .45, N)
              * (1 + .012 * np.minimum(age - 18, 30))).round(-2)
    residential = np.where(product == "mortgage", rng.choice(["owner_mortgaged", "renter"], N, p=[.55, .45]),
                           rng.choice(["owner", "owner_mortgaged", "renter", "with_parents"], N,
                                      p=[.25, .30, .35, .10]))
    dependants = rng.choice([0, 1, 2, 3, 4], N, p=[.38, .24, .24, .10, .04])

    # --- credit history (credit bureau) ------------------------------------------------
    latent = rng.normal(0, 1, N)          # unobserved creditworthiness
    bureau = np.clip(650 + 75 * latent + rng.normal(0, 35, N)
                     + 1.2 * np.minimum(emp_years, 20), 300, 900).round()
    thin_file = rng.random(N) < np.where(age < 25, .30, .06)
    bureau = np.where(thin_file, np.nan, bureau)
    n_loans = np.minimum(rng.poisson(np.clip(1.4 - .25 * latent, .1, None)), 9)
    dpd_hist = np.select([latent < -1.6, latent < -1.0, latent < -.4],
                         [rng.choice([30, 60, 90], N, p=[.5, .3, .2]),
                          rng.choice([0, 30, 60], N, p=[.45, .4, .15]),
                          rng.choice([0, 30], N, p=[.85, .15])], 0)

    # --- facility ---------------------------------------------------------------------
    amount = np.select(
        [product == "mortgage", product == "auto_loan", product == "consumer_loan", product == "credit_card"],
        [income * rng.uniform(2.5, 5.5, N), rng.uniform(8000, 45000, N), rng.uniform(1500, 35000, N),
         rng.choice([1000, 2000, 3000, 5000, 8000, 10000], N)],
        rng.choice([500, 1000, 2000, 3000, 5000], N)).round(-2)
    term = np.select(
        [product == "mortgage", product == "auto_loan", product == "consumer_loan"],
        [rng.choice([180, 240, 300, 360], N), rng.choice([36, 48, 60, 72, 84], N),
         rng.choice([12, 24, 36, 48, 60, 84], N)], 12)
    is_revolving = np.isin(product, ["credit_card", "overdraft"])
    utilisation = np.where(is_revolving, np.clip(rng.beta(2, 3, N) - .15 * latent, 0, 1), 1.0)
    ead = np.where(is_revolving, amount * (utilisation + .75 * (1 - utilisation)), amount).round(2)  # CCF 75 %
    collateral = np.select([product == "mortgage", product == "auto_loan"],
                           ["residential_property", "vehicle"], "none")
    ltv = np.select([product == "mortgage", product == "auto_loan"],
                    [np.clip(rng.normal(78, 14, N), 30, 110), np.clip(rng.normal(85, 12, N), 40, 120)],
                    np.nan).round(1)
    rate = np.select(
        [product == "mortgage", product == "auto_loan", product == "consumer_loan", product == "credit_card"],
        [3.4, 6.2, 8.5, 17.9], 12.5) + rng.normal(0, .6, N) - .35 * latent
    annual_payment = np.where(is_revolving, .05 * amount * 12,
                              amount * (rate / 1200) / (1 - (1 + rate / 1200) ** -term) * 12)
    existing_debt_service = n_loans * rng.uniform(1200, 4200, N)
    dti = np.clip(100 * (annual_payment + existing_debt_service) / np.maximum(income, 1), 0, 150).round(1)
    income_reported = rng.random(N) > .04            # some incomes not declared
    income = np.where(income_reported, income, np.nan)

    # --- target: default within 12 months (Basel II 90+ DPD) ------------------------------
    logit = (-3.35 - .95 * latent
             + np.select([product == "credit_card", product == "consumer_loan", product == "overdraft",
                          product == "mortgage"], [.45, .35, .55, -.75], 0)
             + .028 * np.maximum(dti - 35, 0)
             + np.where(product == "mortgage", .035 * np.maximum(np.nan_to_num(ltv) - 85, 0), 0)
             + np.select([employment == "unemployed", employment == "temporary",
                          employment == "self_employed"], [1.1, .45, .25], 0)
             + .30 * (dpd_hist >= 60) + .55 * thin_file + .45 * (channel == "broker")
             + .9 * (utilisation > .85) * is_revolving
             - .18 * np.log1p(np.minimum(emp_years, 25))
             + np.select([np.isin(country, ["BG", "RO"]), np.isin(country, ["IT", "PT", "ES", "PL"])], [.35, .15], 0)
             + .25 * (age < 25))
    default = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

    # --- bank's internal rating at origination (from application information only) ----------
    score = latent + rng.normal(0, .55, N)
    grade = np.clip(np.digitize(-score, np.quantile(-score, np.linspace(0, 1, 9)[1:-1])) + 1, 1, 8)
    grade = np.where(thin_file, np.minimum(grade + 1, 8), grade)
    lgd = np.select([product == "mortgage", product == "auto_loan"],
                    [np.clip(10 + .35 * np.maximum(np.nan_to_num(ltv) - 60, 0), 10, 45), 35], 75.0)
    lgd = (lgd + rng.normal(0, 3, N)).clip(5, 95).round(1)

    df = pd.DataFrame({
        "application_id": [f"APP{i:06d}" for i in range(1, N + 1)],
        "application_date": app_date.strftime("%Y-%m-%d"),
        "country": country,
        "channel": channel,
        "product_type": product,
        "exposure_class": exposure_class,
        "loan_amount_eur": amount,
        "ead_eur": ead,
        "term_months": term,
        "interest_rate_pct": rate.round(2),
        "collateral_type": collateral,
        "ltv_pct": ltv,
        "applicant_age": age,
        "employment_type": employment,
        "employment_years": emp_years,
        "annual_income_eur": income,
        "residential_status": residential,
        "dependants": dependants,
        "debt_to_income_pct": dti,
        "existing_loans": n_loans,
        "max_dpd_24m": dpd_hist,
        "bureau_score": bureau,
        "credit_utilisation_pct": np.where(is_revolving, (100 * utilisation).round(1), np.nan),
        "internal_rating_grade": grade,
        "lgd_pct": lgd,
        "default_12m": default,
    })

    df["risk_score"] = (logit + np.random.default_rng(seed + 1).normal(0, 0.5, N)).round(4)
    return df


def features(df):
    """(X as a DataFrame with categorical nominal columns, predictor types)."""
    feats = [c for c in df.columns if c not in DROP]
    X = df[feats].copy()
    for c in NOMINAL:
        X[c] = X[c].astype("category")
    types = {c: ("nominal" if c in NOMINAL else "ordinal" if c in ORDINAL else "continuous")
             for c in feats}
    return X, types
