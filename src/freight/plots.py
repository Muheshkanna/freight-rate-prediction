from __future__ import annotations

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TEAL, GREY, ORANGE = "#064A56", "#9DAFB3", "#D9822B"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E9EA", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_split_timeline(tr: pd.DataFrame, va: pd.DataFrame, folds: list[dict], path):
    fig, ax = plt.subplots(figsize=(8.2, 2.6), dpi=200)
    t0, t1 = tr["date"].min(), tr["date"].max()
    v0, v1 = va["date"].min(), va["date"].max()
    ax.barh(2, (t1 - t0).days, left=t0, color=TEAL, height=0.5)
    ax.barh(1, (v1 - v0).days, left=v0, color=ORANGE, height=0.5)
    ax.set_yticks([2, 1])
    ax.set_yticklabels(["train_test.csv\n(labelled)", "validation.csv\n(to predict)"])
    for f in folds:
        ax.axvline(pd.Timestamp(f["start"]), color="white", lw=1.2, ymin=0.55, ymax=0.95)
    ax.annotate("CV test months: Jul, Aug, Sep, Oct (each trained only on earlier data)",
                xy=(pd.Timestamp("2025-07-01"), 2.32), xytext=(pd.Timestamp("2025-01-10"), 2.75),
                fontsize=8, color="#455A60", arrowprops=dict(arrowstyle="-", color="#455A60"))
    ax.set_ylim(0.5, 3.1)
    ax.set_title("Validation set lies entirely after the training period", loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cv_summary(summary: pd.DataFrame, path):
    names = {"naive_lane_rpm": "Naive lane\nrate/mile", "ridge_log_rate": "Ridge", "huber_linear": "Huber\nlinear",
             "lgbm_l1_log_rate": "LightGBM\n(L1)", "blend_huber_lgbm": "Blend\n(final)"}
    order = ["naive_lane_rpm", "ridge_log_rate", "huber_linear", "lgbm_l1_log_rate", "blend_huber_lgbm"]
    s = summary.loc[order]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    bars = ax.bar([names[i] for i in order], s["MAE"], color=[GREY] * 4 + [TEAL], width=0.6)
    for b, v in zip(bars, s["MAE"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"${v:,.0f}", ha="center", fontsize=8.5)
    ax.set_ylabel("MAE ($), mean of 4 time folds")
    ax.set_title("Time-based cross-validation error", loc="left", fontsize=11, fontweight="bold")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_monthly_rpm(tr: pd.DataFrame, path):
    d = tr.assign(rpm=tr["posted_rate"] / tr["distance"], m=tr["date"].dt.to_period("M").dt.to_timestamp())
    g = d.groupby("m")["rpm"].median()
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
    ax.plot(g.index, g.values, color=TEAL, marker="o", lw=2)
    ax.set_ylabel("Median $ per mile")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.set_xticks(g.index)
    ax.set_title("Rate per mile drifts about +-5% over the year", loc="left", fontsize=11, fontweight="bold")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
