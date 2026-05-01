from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels.formula.api as smf


ROOT = Path("/Users/fengbowen/Desktop/claude/mathmatic")
DATA_PATH = ROOT / "C题" / "附件.xlsx"
OUTPUT_DIR = ROOT / "outputs" / "problem1"
FIG_DIR = OUTPUT_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_gestational_week(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace(" ", "")
    if "w+" in text:
        week, day = text.split("w+")
        return float(week) + float(day) / 7.0
    if text.endswith("w"):
        return float(text[:-1])
    return np.nan


def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH, sheet_name="男胎检测数据")
    df["检测孕周数值"] = df["检测孕周"].apply(parse_gestational_week)
    df = df.rename(columns={"唯一比对的读段数  ": "唯一比对读段数"})
    cols = [
        "孕妇代码",
        "年龄",
        "身高",
        "体重",
        "孕妇BMI",
        "检测孕周数值",
        "Y染色体浓度",
        "GC含量",
        "原始读段数",
        "在参考基因组上比对的比例",
        "重复读段的比例",
        "唯一比对读段数",
    ]
    return df[cols].dropna().copy()


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    core = ["检测孕周数值", "孕妇BMI", "年龄"]
    extended = [
        "检测孕周数值",
        "孕妇BMI",
        "年龄",
        "身高",
        "体重",
        "GC含量",
        "原始读段数",
        "在参考基因组上比对的比例",
        "重复读段的比例",
        "唯一比对读段数",
    ]
    y = df["Y染色体浓度"]
    groups = df["孕妇代码"]
    cv = GroupKFold(n_splits=5)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    core_spline = ColumnTransformer(
        [
            ("gw", SplineTransformer(n_knots=5, degree=3, include_bias=False), ["检测孕周数值"]),
            ("bmi", SplineTransformer(n_knots=5, degree=3, include_bias=False), ["孕妇BMI"]),
            ("age", SplineTransformer(n_knots=4, degree=3, include_bias=False), ["年龄"]),
        ],
        remainder="drop",
    )
    ext_spline = ColumnTransformer(
        [
            ("gw", SplineTransformer(n_knots=5, degree=3, include_bias=False), ["检测孕周数值"]),
            ("bmi", SplineTransformer(n_knots=5, degree=3, include_bias=False), ["孕妇BMI"]),
            ("age", SplineTransformer(n_knots=4, degree=3, include_bias=False), ["年龄"]),
            ("rest", "passthrough", ["身高", "体重", "GC含量", "原始读段数", "在参考基因组上比对的比例", "重复读段的比例", "唯一比对读段数"]),
        ],
        remainder="drop",
    )

    models = [
        (
            "线性回归(核心变量)",
            df[core],
            Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())]),
        ),
        (
            "二次多项式Ridge(核心变量)",
            df[core],
            Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("sc", StandardScaler()),
                    ("ridge", Ridge(alpha=1.0)),
                ]
            ),
        ),
        (
            "样条加性模型/GAM近似(核心变量)",
            df[core],
            Pipeline([("spl", core_spline), ("ridge", Ridge(alpha=1.0))]),
        ),
        (
            "随机森林(核心变量)",
            df[core],
            Pipeline(
                [
                    (
                        "rf",
                        RandomForestRegressor(
                            n_estimators=400,
                            max_depth=8,
                            min_samples_leaf=8,
                            random_state=42,
                            n_jobs=1,
                        ),
                    )
                ]
            ),
        ),
        (
            "梯度提升树(核心变量)",
            df[core],
            Pipeline(
                [
                    (
                        "gb",
                        GradientBoostingRegressor(
                            random_state=42,
                            n_estimators=300,
                            learning_rate=0.05,
                            max_depth=3,
                            subsample=0.8,
                        ),
                    )
                ]
            ),
        ),
        (
            "线性回归(扩展变量)",
            df[extended],
            Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())]),
        ),
        (
            "样条加性模型/GAM近似(扩展变量)",
            df[extended],
            Pipeline([("prep", ext_spline), ("sc", StandardScaler(with_mean=False)), ("ridge", Ridge(alpha=2.0))]),
        ),
    ]

    rows: list[dict] = []
    for name, X, model in models:
        scores = cross_validate(model, X, y, cv=cv, groups=groups, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "model": name,
                "rmse_mean": -scores["test_rmse"].mean(),
                "rmse_std": scores["test_rmse"].std(),
                "mae_mean": -scores["test_mae"].mean(),
                "r2_mean": scores["test_r2"].mean(),
                "r2_std": scores["test_r2"].std(),
            }
        )

    out = pd.DataFrame(rows).sort_values("rmse_mean")
    out.to_csv(OUTPUT_DIR / "problem1_model_comparison.csv", index=False, encoding="utf-8-sig")
    return out


def spline_significance(df: pd.DataFrame) -> pd.DataFrame:
    full_formula = 'Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=5, degree=3) + bs(Q("孕妇BMI"), df=5, degree=3) + bs(年龄, df=4, degree=3)'
    no_g_formula = 'Q("Y染色体浓度") ~ bs(Q("孕妇BMI"), df=5, degree=3) + bs(年龄, df=4, degree=3)'
    no_b_formula = 'Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=5, degree=3) + bs(年龄, df=4, degree=3)'
    no_a_formula = 'Q("Y染色体浓度") ~ bs(Q("检测孕周数值"), df=5, degree=3) + bs(Q("孕妇BMI"), df=5, degree=3)'

    full = smf.ols(full_formula, data=df).fit()
    reduced = {
        "孕周": smf.ols(no_g_formula, data=df).fit(),
        "BMI": smf.ols(no_b_formula, data=df).fit(),
        "年龄": smf.ols(no_a_formula, data=df).fit(),
    }

    rows = [
        {
            "model": "样条OLS(完整模型)",
            "AIC": full.aic,
            "BIC": full.bic,
            "R2": full.rsquared,
            "adj_R2": full.rsquared_adj,
        },
        {
            "model": "线性OLS(对照模型)",
            "AIC": smf.ols('Q("Y染色体浓度") ~ Q("检测孕周数值") + Q("孕妇BMI") + 年龄', data=df).fit().aic,
            "BIC": smf.ols('Q("Y染色体浓度") ~ Q("检测孕周数值") + Q("孕妇BMI") + 年龄', data=df).fit().bic,
            "R2": smf.ols('Q("Y染色体浓度") ~ Q("检测孕周数值") + Q("孕妇BMI") + 年龄', data=df).fit().rsquared,
            "adj_R2": smf.ols('Q("Y染色体浓度") ~ Q("检测孕周数值") + Q("孕妇BMI") + 年龄', data=df).fit().rsquared_adj,
        },
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "problem1_spline_fit_metrics.csv", index=False, encoding="utf-8-sig")

    test_rows = []
    for name, model in reduced.items():
        lr = 2 * (full.llf - model.llf)
        df_diff = int(full.df_model - model.df_model)
        p_value = chi2.sf(lr, df_diff)
        test_rows.append({"factor": name, "LR_stat": lr, "df_diff": df_diff, "p_value": p_value})

    out = pd.DataFrame(test_rows)
    out.to_csv(OUTPUT_DIR / "problem1_spline_significance.csv", index=False, encoding="utf-8-sig")
    return out


def draw_lowess(df: pd.DataFrame) -> Path:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    specs = [
        ("检测孕周数值", "孕周 (周)", "#1f77b4"),
        ("孕妇BMI", "BMI", "#2ca02c"),
        ("年龄", "年龄 (岁)", "#ff7f0e"),
    ]

    for ax, (col, xlabel, color) in zip(axes, specs):
        x = df[col].to_numpy()
        y = df["Y染色体浓度"].to_numpy() * 100
        ax.scatter(x, y, s=12, alpha=0.25, color=color)
        smoothed = lowess(y, x, frac=0.3, return_sorted=True)
        ax.plot(smoothed[:, 0], smoothed[:, 1], color="#d62728", linewidth=2.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Y染色体浓度 (%)")
        ax.set_title(f"{xlabel} 与 Y 染色体浓度")

    fig.suptitle("问题一的非线性相关特性（LOWESS）", fontsize=14)
    fig.tight_layout()
    out_path = FIG_DIR / "figure5_lowess_relationships.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    comparison = compare_models(df)
    significance = spline_significance(df)
    fig_path = draw_lowess(df)

    print("Best model:")
    print(comparison.iloc[0].to_dict())
    print("Significance:")
    print(significance.to_dict(orient="records"))
    print(fig_path)


if __name__ == "__main__":
    main()
