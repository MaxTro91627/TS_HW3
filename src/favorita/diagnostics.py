from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from favorita.data import load_processed_frame
from favorita.paths import ensure_directories


def build_train_diagnostics(config: dict, output_dir: str | Path = "results/analysis") -> list[Path]:
    panel = load_processed_frame(config, "panel")[["ds", "y", "family", "unique_id", "onpromotion"]].copy()
    output_path = Path(output_dir)
    ensure_directories(output_path)

    plt.style.use("seaborn-v0_8-whitegrid")
    generated: list[Path] = []

    daily = panel.groupby("ds", as_index=False)["y"].sum().sort_values("ds")
    daily["rolling_7"] = daily["y"].rolling(7, min_periods=1).mean()
    daily["promo_share"] = (
        panel.groupby("ds", as_index=False)["onpromotion"].mean().sort_values("ds")["onpromotion"]
    )

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(daily["ds"], daily["y"], color="#7aa6d1", linewidth=1.2, alpha=0.7, label="Дневные продажи")
    ax1.plot(daily["ds"], daily["rolling_7"], color="#12324a", linewidth=2.2, label="7-дневное скользящее среднее")
    ax1.set_title("Итоговый train: суммарные дневные продажи")
    ax1.set_xlabel("Дата")
    ax1.set_ylabel("Сумма продаж")
    ax2 = ax1.twinx()
    ax2.plot(daily["ds"], daily["promo_share"], color="#d17a22", linewidth=1.2, alpha=0.6, label="Доля onpromotion")
    ax2.set_ylabel("Доля рядов с onpromotion")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    path = output_path / "daily_total_sales.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(path)

    daily["weekday"] = daily["ds"].dt.day_name()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_ru = {
        "Monday": "Пн",
        "Tuesday": "Вт",
        "Wednesday": "Ср",
        "Thursday": "Чт",
        "Friday": "Пт",
        "Saturday": "Сб",
        "Sunday": "Вс",
    }
    weekday_profile = daily.groupby("weekday", as_index=False)["y"].mean()
    weekday_profile["weekday"] = pd.Categorical(weekday_profile["weekday"], categories=weekday_order, ordered=True)
    weekday_profile = weekday_profile.sort_values("weekday")
    weekday_profile["weekday_ru"] = weekday_profile["weekday"].map(weekday_ru)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(weekday_profile["weekday_ru"], weekday_profile["y"], color="#1f4e79")
    ax.set_title("Средние продажи по дням недели")
    ax.set_xlabel("День недели")
    ax.set_ylabel("Средняя сумма продаж")
    fig.tight_layout()
    path = output_path / "weekday_seasonality.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(path)

    family_daily = panel.groupby(["ds", "family"], as_index=False)["y"].sum()
    top_families = (
        family_daily.groupby("family", as_index=False)["y"]
        .sum()
        .sort_values("y", ascending=False)
        .head(6)["family"]
        .tolist()
    )
    family_wide = (
        family_daily[family_daily["family"].isin(top_families)]
        .pivot(index="ds", columns="family", values="y")
        .fillna(0.0)
        .sort_index()
    )
    family_roll = family_wide.rolling(7, min_periods=1).mean()
    family_norm = family_roll.divide(family_roll.max(axis=0), axis=1)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for family in top_families:
        ax.plot(family_norm.index, family_norm[family], linewidth=2, label=family)
    ax.set_title("Нормализованные 7-дневные тренды топ-6 семейств")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Нормализованный уровень")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    path = output_path / "top_families_trend.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(path)

    series_totals = panel.groupby(["family", "unique_id"], as_index=False)["y"].sum()
    sample_ids = (
        series_totals[series_totals["family"].isin(top_families[:4])]
        .sort_values(["family", "y"], ascending=[True, False])
        .groupby("family", sort=False)
        .head(1)[["family", "unique_id"]]
    )
    sample_frame = panel.merge(sample_ids, on=["family", "unique_id"], how="inner")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    axes = axes.flatten()
    for ax, row in zip(axes, sample_ids.itertuples(index=False), strict=False):
        series = sample_frame[sample_frame["unique_id"] == row.unique_id].sort_values("ds")
        ax.plot(series["ds"], series["y"], color="#12324a", linewidth=1.1)
        ax.set_title(f"{row.family} | {row.unique_id}")
        ax.set_ylabel("Продажи")
    for ax in axes[len(sample_ids) :]:
        ax.axis("off")
    fig.suptitle("Примеры отдельных рядов из train", fontsize=14)
    fig.tight_layout()
    path = output_path / "sample_series_raw.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(path)

    return generated
