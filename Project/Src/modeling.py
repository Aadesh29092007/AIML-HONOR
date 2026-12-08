"""Unit II - Patsy formulas, statsmodels diagnostics and scikit-learn benchmarks.

Leakage control: the train/test split is *temporal* (last 25 % of days held out).
Patsy stateful transforms (spline knots, centring) are learnt on train only and
replayed on test with ``build_design_matrices``; every scikit-learn transform
lives inside a ``Pipeline`` so cross-validation re-fits it per fold.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan, het_goldfeldquandt, het_white
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

# ----------------------------------------------------------------------------- formulas
# Boundary knots are fixed to the physical domain [0, 30] km (distance is clipped upstream) so that
# design matrices replayed on future days never hit a point outside the train-time spline support.
COMMON = ("C(peak_period, Treatment('midday')) + C(weather, Treatment('clear')) "
          "+ C(rider_type, Sum) + C(city, Helmert) + congestion + n_items + batch_position + queue_wait_min")
FORMULAS = {
    "M0_linear_distance": f"duration_min ~ distance_km + {COMMON}",
    "M1_bspline_distance": f"duration_min ~ bs(distance_km, df=5, degree=3, lower_bound=0, upper_bound=30) + {COMMON}",
    # peak-hour x distance-spline interaction: is_peak is 0/1 so the product adds only
    # peak-specific curvature (no collinearity with the main spline)
    "M2_spline_peak_interaction": (f"duration_min ~ cr(distance_km, df=5, constraints='center', lower_bound=0, upper_bound=30) + is_peak:bs(distance_km, df=3, lower_bound=0, upper_bound=30) "
                                   f"+ C(peak_period, Treatment('midday')):congestion + {COMMON}"),
}
LOG_FORMULA = FORMULAS["M2_spline_peak_interaction"].replace("duration_min ~", "np.log(duration_min) ~")


def temporal_split(df: pd.DataFrame, test_frac: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = np.sort(df["date"].unique())
    cut = dates[int(len(dates) * (1 - test_frac))]
    return df[df["date"] < cut].copy(), df[df["date"] >= cut].copy()


def _metrics(y, p) -> dict:
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)), "within_5min": float(np.mean(np.abs(y - p) <= 5))}


def fit_patsy_models(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit the formula family with patsy+statsmodels; compare fit and test error."""
    out, fitted = {}, {}
    for name, formula in FORMULAS.items():
        y, X = patsy.dmatrices(formula, train, return_type="dataframe", NA_action="raise")
        res = sm.OLS(y, X).fit()
        (Xt,) = patsy.build_design_matrices([X.design_info], test, return_type="dataframe")
        pred = res.predict(Xt)
        fitted[name] = (res, X, y, Xt)
        out[name] = {"n_params": int(res.df_model + 1), "adj_R2": float(res.rsquared_adj),
                     "AIC": float(res.aic), "BIC": float(res.bic), **{f"test_{k}": v for k, v in
                                                                     _metrics(test.duration_min, pred).items()}}
    # nested-model F test: does the spline beat a linear distance term?
    f_val, p_val, df_diff = fitted["M1_bspline_distance"][0].compare_f_test(fitted["M0_linear_distance"][0])
    out["F_test_spline_vs_linear"] = {"F": float(f_val), "p": float(p_val), "df_diff": float(df_diff)}
    return {"table": out, "fitted": fitted}


def heteroskedasticity_report(res, X: pd.DataFrame, y: pd.DataFrame, train: pd.DataFrame,
                              Xt: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Diagnose (BP, White, Goldfeld-Quandt) and remedy (HC3, FGLS/WLS, log-link)."""
    resid = res.resid
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(resid, X)
    # White test on a compact design (spline + key regressors) to keep aux regression tractable
    Xw = sm.add_constant(train[["distance_km", "congestion", "queue_wait_min", "n_items"]].to_numpy())
    w_lm, w_p, _, _ = het_white(resid.to_numpy(), Xw)
    order = np.argsort(train["distance_km"].to_numpy())
    gq_f, gq_p, _ = het_goldfeldquandt(y.to_numpy()[order].ravel(), X.to_numpy()[order], split=0.4, drop=0.2)

    robust = res.get_robustcov_results(cov_type="HC3")
    se_ratio = pd.Series(np.asarray(res.HC3_se) / np.asarray(res.bse), index=X.columns)

    # FGLS: model log(e^2) as a function of the regressors, weight by 1/sigma^2
    aux = sm.OLS(np.log(resid ** 2 + 1e-8), X).fit()
    sigma2 = np.exp(aux.fittedvalues)
    wls = sm.WLS(y, X, weights=1.0 / sigma2).fit()
    wres = wls.resid * np.sqrt(1.0 / sigma2)
    bp_wls = het_breuschpagan(wres, X)

    ylog, Xlog = patsy.dmatrices(LOG_FORMULA, train, return_type="dataframe")
    logres = sm.OLS(ylog, Xlog).fit()
    bp_log = het_breuschpagan(logres.resid, Xlog)
    (Xlt,) = patsy.build_design_matrices([Xlog.design_info], test, return_type="dataframe")
    smear = np.mean(np.exp(logres.resid))                     # Duan smearing retransformation
    pred_log = np.exp(logres.predict(Xlt)) * smear

    return {
        "breusch_pagan": {"LM": float(bp_lm), "p": float(bp_p), "F": float(bp_f), "F_p": float(bp_fp)},
        "white": {"LM": float(w_lm), "p": float(w_p)},
        "goldfeld_quandt_by_distance": {"F": float(gq_f), "p": float(gq_p)},
        "hc3_se_inflation_top": se_ratio.sort_values(ascending=False).head(6).round(3).to_dict(),
        "wls_breusch_pagan_p": float(bp_wls[1]), "wls_breusch_pagan_LM": float(bp_wls[0]),
        "log_model_breusch_pagan_LM": float(bp_log[0]),
        "test_OLS": _metrics(test.duration_min, res.predict(Xt)),
        "test_WLS": _metrics(test.duration_min, wls.predict(Xt)),
        "test_logOLS_smearing": _metrics(test.duration_min, pred_log),
        "_wls": wls, "_robust": robust,
    }


def log_model_predictions(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """log-duration OLS on the M2 design, back-transformed with Duan's smearing factor."""
    ylog, Xlog = patsy.dmatrices(LOG_FORMULA, train, return_type="dataframe")
    logres = sm.OLS(ylog, Xlog).fit()
    (Xlt,) = patsy.build_design_matrices([Xlog.design_info], test, return_type="dataframe")
    return np.exp(logres.predict(Xlt).to_numpy()) * np.mean(np.exp(logres.resid))


def arima_demand_diagnostics(deliveries: pd.DataFrame) -> dict:
    """Hourly mean delivery duration -> SARIMAX with ADF + Ljung-Box residual diagnostics."""
    s = (deliveries.set_index("dispatched_at")["duration_min"].resample("1h").mean()
         .interpolate(limit_direction="both"))
    adf_stat, adf_p, *_ = adfuller(s)
    train, test = s.iloc[:-24], s.iloc[-24:]
    model = SARIMAX(train, order=(1, 0, 1), seasonal_order=(1, 0, 0, 24), trend="c").fit(disp=False)
    lb = acorr_ljungbox(model.resid, lags=[24], return_df=True)
    fc = model.forecast(24)
    return {"ADF_stat": float(adf_stat), "ADF_p": float(adf_p), "AIC": float(model.aic),
            "ljung_box_Q24": float(lb.lb_stat.iloc[0]), "ljung_box_p": float(lb.lb_pvalue.iloc[0]),
            "forecast_MAE_24h": float(np.mean(np.abs(fc.to_numpy() - test.to_numpy())))}


# ----------------------------------------------------------------------------- scikit-learn
NUM = ["distance_km", "direct_km", "congestion", "n_items", "weight_kg", "batch_size", "batch_position",
       "queue_wait_min", "wave_size", "temp_c", "precip_mm", "hour_sin", "hour_cos", "is_weekend"]
CAT = ["city", "rider_type", "weather", "peak_period", "hub_id"]


def add_cyclic(df: pd.DataFrame) -> pd.DataFrame:
    frac = (df["dispatched_at"].dt.hour + df["dispatched_at"].dt.minute / 60) / 24
    return df.assign(hour_sin=np.sin(2 * np.pi * frac), hour_cos=np.cos(2 * np.pi * frac))


def make_preprocessor(spline: bool) -> ColumnTransformer:
    num = [c for c in NUM if not (spline and c == "distance_km")]
    parts = [("num", StandardScaler(), num),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)]
    if spline:
        parts.insert(0, ("spline", SplineTransformer(n_knots=6, degree=3), ["distance_km"]))
    return ColumnTransformer(parts)


def sklearn_models() -> dict[str, Pipeline]:
    return {
        "LinearRegression": Pipeline([("prep", make_preprocessor(False)), ("model", LinearRegression())]),
        "Ridge+Spline": Pipeline([("prep", make_preprocessor(True)), ("model", Ridge(alpha=1.0))]),
        "KNN(k=25)": Pipeline([("prep", make_preprocessor(False)), ("model", KNeighborsRegressor(25, weights="distance"))]),
        "RandomForest": Pipeline([("prep", make_preprocessor(False)),
                                  ("model", RandomForestRegressor(200, max_depth=18, min_samples_leaf=3,
                                                                  n_jobs=-1, random_state=18))]),
        "HistGradientBoosting": Pipeline([("prep", make_preprocessor(False)),
                                          ("model", HistGradientBoostingRegressor(max_iter=500, learning_rate=0.06,
                                                                                  max_leaf_nodes=48, l2_regularization=1.0,
                                                                                  random_state=18))]),
    }


def benchmark_sklearn(train: pd.DataFrame, test: pd.DataFrame, cv_folds: int = 5):
    train, test = add_cyclic(train), add_cyclic(test)
    Xtr, ytr, Xte, yte = train[NUM + CAT], train.duration_min, test[NUM + CAT], test.duration_min
    groups = train["date"].dt.strftime("%Y-%m-%d")       # whole days per fold -> no temporal leakage
    cv = GroupKFold(n_splits=min(cv_folds, groups.nunique()))
    rows, preds = [], {}
    for name, pipe in sklearn_models().items():
        cvres = cross_validate(pipe, Xtr, ytr, groups=groups, cv=cv, n_jobs=1,
                               scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"})
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = pipe.predict(Xte)
        pred_ms = (time.perf_counter() - t0) * 1000 / len(Xte) * 1000
        preds[name] = p
        rows.append({"model": name, "cv_MAE": -cvres["test_mae"].mean(), "cv_MAE_sd": cvres["test_mae"].std(),
                     "cv_RMSE": -cvres["test_rmse"].mean(), "cv_R2": cvres["test_r2"].mean(),
                     **{f"test_{k}": v for k, v in _metrics(yte, p).items()},
                     "fit_seconds": fit_s, "predict_ms_per_1k": pred_ms})
    table = pd.DataFrame(rows).sort_values("test_MAE").reset_index(drop=True)
    return table, preds
