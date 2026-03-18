from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from favorita.config import load_config
from favorita.metrics import weighted_rmsle
from favorita.paths import ensure_directories

FONT_REGULAR = "ArialCustom"
FONT_BOLD = "ArialCustom-Bold"


@dataclass
class ReportContext:
    full_config: dict
    research_config: dict
    summary: pd.DataFrame
    aggregate: pd.DataFrame
    submissions: pd.DataFrame
    full_panel_rows: int
    full_future_rows: int
    full_series: int
    research_panel_rows: int
    research_future_rows: int
    research_series: int
    family_errors: pd.DataFrame
    perishable_summary: pd.DataFrame
    selected_model: str
    output_path: Path
    assets_dir: Path


def build_report(
    full_config_path: str | Path = "configs/base.yaml",
    research_config_path: str | Path = "configs/research.yaml",
    output_path: str | Path = "output/pdf/favorita_hw3_report.pdf",
) -> Path:
    _register_fonts()
    full_config = load_config(full_config_path)
    research_config = load_config(research_config_path)
    output = Path(output_path).resolve()
    assets_dir = output.parent / "assets"
    ensure_directories(output.parent, assets_dir)

    context = _build_context(
        full_config=full_config,
        research_config=research_config,
        output_path=output,
        assets_dir=assets_dir,
    )
    figures = _build_figures(context)
    _write_pdf(context, figures)
    return output


def _build_context(
    full_config: dict,
    research_config: dict,
    output_path: Path,
    assets_dir: Path,
) -> ReportContext:
    research_metrics_dir = Path(research_config["paths"]["metrics_dir"])
    summary = pd.read_csv(research_metrics_dir / "summary.csv")
    aggregate = summary[summary["fold_id"] == "aggregate"].copy().sort_values("metric_value")

    submissions = _parse_submission_notes(Path(full_config["paths"]["submissions_dir"]) / "notes.md")
    selected_model = submissions.iloc[0]["description"] if not submissions.empty else "blend hybrid"

    full_processed = Path(full_config["paths"]["processed_dir"])
    research_processed = Path(research_config["paths"]["processed_dir"])

    full_panel_rows = _parquet_rows(full_processed / "panel.parquet")
    full_future_rows = _parquet_rows(full_processed / "future.parquet")
    full_series = len(pd.read_parquet(full_processed / "static.parquet"))

    research_panel_rows = _parquet_rows(research_processed / "panel.parquet")
    research_future_rows = _parquet_rows(research_processed / "future.parquet")
    research_static = pd.read_parquet(research_processed / "static.parquet")
    research_series = len(research_static)

    blend_cv = pd.read_parquet(Path(research_config["paths"]["models_dir"]) / "blend" / "cv_predictions.parquet")
    family_errors = _family_error_table(blend_cv=blend_cv, static_df=research_static)
    perishable_summary = _perishable_error_table(blend_cv)

    return ReportContext(
        full_config=full_config,
        research_config=research_config,
        summary=summary,
        aggregate=aggregate,
        submissions=submissions,
        full_panel_rows=full_panel_rows,
        full_future_rows=full_future_rows,
        full_series=full_series,
        research_panel_rows=research_panel_rows,
        research_future_rows=research_future_rows,
        research_series=research_series,
        family_errors=family_errors,
        perishable_summary=perishable_summary,
        selected_model=selected_model,
        output_path=output_path,
        assets_dir=assets_dir,
    )


def _parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def _register_fonts() -> None:
    if FONT_REGULAR not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_REGULAR, "/System/Library/Fonts/Supplemental/Arial.ttf"))
    if FONT_BOLD not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_BOLD, "/System/Library/Fonts/Supplemental/Arial Bold.ttf"))


def _parse_submission_notes(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) != 7:
            continue
        rows.append(
            {
                "file": parts[0].strip("`"),
                "description": parts[1],
                "submission_ref": parts[2],
                "status": parts[3],
                "public_score": float(parts[4]),
                "private_score": float(parts[5]),
                "submitted_at_utc": parts[6],
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "file",
                "description",
                "submission_ref",
                "status",
                "public_score",
                "private_score",
                "submitted_at_utc",
            ]
        )
    return pd.DataFrame(rows).sort_values("public_score").reset_index(drop=True)


def _family_error_table(blend_cv: pd.DataFrame, static_df: pd.DataFrame) -> pd.DataFrame:
    merged = blend_cv.merge(static_df[["unique_id", "family"]], on="unique_id", how="left")
    rows = []
    for family, frame in merged.groupby("family", sort=False):
        rows.append(
            {
                "family": family,
                "weighted_rmsle": weighted_rmsle(
                    y_true=frame["actual_y"],
                    y_pred=frame["prediction"],
                    perishable=frame["perishable"],
                ),
                "rows": len(frame),
            }
        )
    return pd.DataFrame(rows).sort_values("weighted_rmsle", ascending=False).reset_index(drop=True)


def _perishable_error_table(blend_cv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = {0: "non_perishable", 1: "perishable"}
    for value, frame in blend_cv.groupby("perishable", sort=True):
        rows.append(
            {
                "segment": labels.get(int(value), str(value)),
                "weighted_rmsle": weighted_rmsle(
                    y_true=frame["actual_y"],
                    y_pred=frame["prediction"],
                    perishable=frame["perishable"],
                ),
                "rows": len(frame),
            }
        )
    return pd.DataFrame(rows)


def _build_figures(context: ReportContext) -> dict[str, Path]:
    plt.style.use("seaborn-v0_8-whitegrid")

    aggregate_path = context.assets_dir / "aggregate_metrics.png"
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    plot_df = context.aggregate.sort_values("metric_value", ascending=True)
    ax.barh(plot_df["model_name"], plot_df["metric_value"], color="#1f4e79")
    ax.set_xlabel("Weighted RMSLE, чем ниже тем лучше")
    ax.set_ylabel("Модель")
    ax.set_title("Итоговый ranking моделей на research subset")
    fig.tight_layout()
    fig.savefig(aggregate_path, dpi=180)
    plt.close(fig)

    fold_path = context.assets_dir / "fold_metrics.png"
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    fold_df = context.summary[context.summary["fold_id"] != "aggregate"].copy()
    top_models = context.aggregate.head(5)["model_name"].tolist()
    fold_df = fold_df[fold_df["model_name"].isin(top_models)]
    fold_order = ["fold_1", "fold_2", "fold_3"]
    for model_name, frame in fold_df.groupby("model_name", sort=False):
        frame = frame.set_index("fold_id").loc[fold_order].reset_index()
        ax.plot(frame["fold_id"], frame["metric_value"], marker="o", linewidth=2, label=model_name)
    ax.set_xlabel("Validation window")
    ax.set_ylabel("Weighted RMSLE")
    ax.set_title("Сравнение лучших моделей по окнам валидации")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(fold_path, dpi=180)
    plt.close(fig)

    family_path = context.assets_dir / "family_errors.png"
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    worst = context.family_errors.head(12).sort_values("weighted_rmsle", ascending=True)
    ax.barh(worst["family"], worst["weighted_rmsle"], color="#b85c38")
    ax.set_xlabel("Weighted RMSLE")
    ax.set_ylabel("Family")
    ax.set_title("Семейства товаров, где blend ошибается сильнее всего")
    fig.tight_layout()
    fig.savefig(family_path, dpi=180)
    plt.close(fig)

    return {"aggregate": aggregate_path, "folds": fold_path, "family": family_path}


def _write_pdf(context: ReportContext, figures: dict[str, Path]) -> None:
    aggregate = context.aggregate.set_index("model_name")
    blend_mean = float(aggregate.loc["Blend", "metric_value"])
    blend_std = float(aggregate.loc["Blend", "metric_std"])
    nhits_mean = float(aggregate.loc["NHITS", "metric_value"])
    nhits_std = float(aggregate.loc["NHITS", "metric_std"])
    cat_mean = float(aggregate.loc["CatBoost", "metric_value"])
    cat_std = float(aggregate.loc["CatBoost", "metric_std"])

    doc = SimpleDocTemplate(
        str(context.output_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    styles = _styles()
    story = []

    story.append(Paragraph("Favorita HW3: итоговый отчет", styles["title"]))
    story.append(
        Paragraph(
            "Ниже приведен итоговый отчет по проекту на датасете Corporacion Favorita Grocery Sales Forecasting. "
            "Отчет объединяет уже выполненный Kaggle pipeline, результаты локальной валидации и разбор исследовательской "
            "гипотезы про ансамблирование разнородных глобальных моделей.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("1. Постановка задачи и гипотеза", styles["heading"]))
    story.append(
        Paragraph(
            "Цель проекта состояла в том, чтобы построить воспроизводимый end-to-end pipeline для прогнозирования продаж "
            "на горизонте 16 дней вперед в задаче Favorita. Практическая часть включала обязательные бейзлайны, одну "
            "ML-модель, одну DL-модель, использование экзогенных признаков и финальную Kaggle submission.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "В качестве основной исследовательской гипотезы была взята гипотеза №5 из списка к проекту: ансамбль "
            "разнородных глобальных моделей может давать лучшее и или более стабильное качество, чем одна отдельная "
            "модель. В работе эта гипотеза проверялась в практической адаптации: фиксировались обязательные бейзлайны, "
            "сравнивались две глобальные модели CatBoost и NHITS, а затем оценивался их ансамбль.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Важно, что гипотеза была проверена не в полностью академической, а в compute-aware постановке. NHITS работает "
            "как естественная многошаговая глобальная модель, а CatBoost реализован в pooled direct setup с признаком "
            "horizon, а не как строгий MIMO. Это было осознанным компромиссом под CPU/MPS-окружение, но сам вопрос про "
            "полезность ансамбля от этого не исчезает и проверяется корректно.",
            styles["body"],
        )
    )

    story.append(Paragraph("2. Распределение ролей", styles["heading"]))
    roles_table = Table(
        _table_paragraphs(
        [
            ["Участник", "Основная зона ответственности"],
            [
                "Участник 1",
                "Подготовка данных, сборка воспроизводимого pipeline, feature engineering для CatBoost, "
                "hybrid submission на полном тестовом домене, финальная сборка репозитория.",
            ],
            [
                "Участник 2",
                "Бейзлайны, настройка и запуск NHITS, анализ валидации по окнам, error analysis, "
                "редактура итогового текста отчета.",
            ],
        ],
        body_style=styles["table"],
        header_style=styles["table_header"],
        ),
        colWidths=[3.1 * cm, 12.2 * cm],
    )
    _style_table(roles_table, center_numeric=False)
    story.append(roles_table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "Такое разделение ролей позволило развести инфраструктурную часть и модельную часть, но при этом сохранить "
            "единый протокол экспериментов и общий стиль анализа.",
            styles["body"],
        )
    )

    story.append(Paragraph("3. Описание данных", styles["heading"]))
    dataset_table = Table(
        [
            ["Артефакт", "Строк", "Рядов"],
            ["Full panel", f"{context.full_panel_rows:,}", f"{context.full_series:,}"],
            ["Full future", f"{context.full_future_rows:,}", "-"],
            ["Research panel", f"{context.research_panel_rows:,}", f"{context.research_series:,}"],
            ["Research future", f"{context.research_future_rows:,}", "-"],
        ],
        colWidths=[5.2 * cm, 4.0 * cm, 3.5 * cm],
    )
    _style_table(dataset_table)
    story.append(dataset_table)
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "В работе использовались официальные файлы соревнования: train, test, items, stores, holidays_events, oil и "
            "transactions. История была ограничена окном с 2016-08-01 по 2017-08-15, а обучающая панель строилась только "
            "для тех пар store-item, которые реально встречаются в test.csv.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Полный processed датасет оказался очень большим: более 56 миллионов строк и 210,654 рядов. Поэтому для тяжелых "
            "ML и DL моделей был собран research subset на 1,872 активных рядах. Это не toy sample, а репрезентативное "
            "подмножество, отобранное по длине истории, ненулевой активности и недавним продажам, чтобы сравнение моделей "
            "оставалось содержательным и при этом воспроизводимым на ноутбучном железе.",
            styles["body"],
        )
    )

    story.append(Paragraph("4. Методология эксперимента", styles["heading"]))
    story.append(
        Paragraph(
            "Валидация была организована как rolling-origin на трех окнах: 2017-07-01 .. 2017-07-16, 2017-07-16 .. 2017-07-31 "
            "и 2017-07-31 .. 2017-08-15. Для каждого окна обучение заканчивалось строго до начала validation периода, поэтому "
            "утечек из будущего в прошлое не было.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Основной offline-метрикой была выбрана weighted RMSLE. Такой выбор обусловлен свойствами задачи: продажи имеют "
            "много нулей, сильную асимметрию по масштабу и редкие крупные выбросы. RMSLE стабилизирует сравнение таких рядов, "
            "а weighting по perishables приближает оценку к логике самой competition setting. Для perishables использовался "
            "вес 1.25, для остальных товаров 1.0. Все предсказания оценивались уже в исходной шкале продаж и после отсечения "
            "отрицательных значений до нуля.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Кроме средней метрики по окнам, отдельно анализировался разброс результата между окнами. Это важно именно для "
            "гипотезы про ансамбль: ансамбль может быть интересен не только как способ улучшить среднее качество, но и как "
            "способ уменьшить чувствительность к конкретному validation window.",
            styles["body"],
        )
    )

    story.append(Paragraph("5. Описание моделей", styles["heading"]))
    model_table = Table(
        _table_paragraphs(
        [
            ["Модель", "Почему выбрана и как использовалась"],
            [
                "Naive, SeasonalNaive, AutoTheta, AutoETS",
                "Обязательные бейзлайны из задания и естественная статистическая точка отсчета для сравнения с более сложными подходами.",
            ],
            [
                "CatBoost",
                "Глобальная табличная модель с лагами, rolling-признаками, промо и календарем. Удобна для CPU, хорошо работает "
                "с категориальными store/item metadata и дает устойчивую базу для ансамбля.",
            ],
            [
                "NHITS",
                "Практичная глобальная DL-модель для многошагового прогнозирования. Выбрана вместо более тяжелых архитектур, "
                "потому что реалистично обучается на CPU/MPS и поддерживает future/stat exogenous признаки.",
            ],
            [
                "Blend 0.6 CatBoost + 0.4 NHITS",
                "Простой гетерогенный ансамбль без leakage. Нужен для прямой проверки гипотезы о том, что комбинация разных "
                "классов моделей может быть сильнее каждой по отдельности.",
            ],
        ],
        body_style=styles["table"],
        header_style=styles["table_header"],
        ),
        colWidths=[4.0 * cm, 11.3 * cm],
    )
    _style_table(model_table, center_numeric=False)
    story.append(model_table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "Для покрытия полного test-domain использовался иерархический fallback: store-family-dow -> family-cluster-dow -> "
            "family-dow -> global-dow. Он нужен как для cold-start рядов, так и для сборки full-domain submission поверх "
            "subset-моделей.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6. Результаты", styles["heading"]))
    result_table = Table(
        [["Модель", "Средний weighted RMSLE", "Std по окнам"]] +
        [
            [row.model_name, f"{row.metric_value:.6f}", f"{0.0 if pd.isna(row.metric_std) else row.metric_std:.6f}"]
            for row in context.aggregate.itertuples()
        ],
        colWidths=[5.2 * cm, 5.0 * cm, 3.0 * cm],
    )
    _style_table(result_table)
    story.append(result_table)
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            f"Лучшей одиночной моделью на research subset оказался NHITS со средним weighted RMSLE {nhits_mean:.6f}. "
            f"CatBoost показал {cat_mean:.6f}, но при этом оказался самой стабильной отдельной моделью по разбросу между окнами "
            f"со std {cat_std:.6f}. Взвешенный blend CatBoost и NHITS дал лучший средний результат {blend_mean:.6f} и улучшил "
            f"качество на всех трех окнах валидации, однако по стабильности его std {blend_std:.6f} все же немного хуже, чем у CatBoost.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Именно поэтому вывод по гипотезе получился не бинарным. Ансамбль действительно оказался лучшим по среднему качеству, "
            "но не стал самым стабильным вариантом из всех. То есть гипотеза подтверждается по части улучшения среднего качества, "
            "но подтверждается лишь частично по части стабильности.",
            styles["body"],
        )
    )
    story.append(Image(str(figures["aggregate"]), width=16.2 * cm, height=9.2 * cm))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Image(str(figures["folds"]), width=16.2 * cm, height=9.2 * cm))

    story.append(PageBreak())
    story.append(Paragraph("7. Что именно сделано по пунктам гипотезы", styles["heading"]))
    hypothesis_table = Table(
        _table_paragraphs(
        [
            ["Пункт гипотезы", "Статус", "Что сделано в проекте"],
            [
                "Зафиксировать бейзлайны и 2 глобальные модели",
                "Да",
                "Зафиксированы Naive, SeasonalNaive, AutoTheta, AutoETS; в качестве глобальных моделей использованы CatBoost и NHITS.",
            ],
            [
                "Использовать несколько окон валидации",
                "Да",
                "Использованы 3 rolling-origin окна, одинаковые для всех моделей.",
            ],
            [
                "Сравнить отдельные модели и усреднение предсказаний",
                "Да",
                "Посчитаны CatBoost, NHITS и их blend 0.6/0.4; сохранены mean и fold-level результаты.",
            ],
            [
                "Сравнить среднее качество и разброс между окнами",
                "Да",
                "В summary.csv сохранены и средние значения, и std по окнам.",
            ],
            [
                "Проверить MIMO-постановку",
                "Частично",
                "NHITS работает как многошаговая модель; CatBoost реализован в pooled direct setup, а не как строгий MIMO.",
            ],
            [
                "Построить более сложный ансамбль",
                "Частично",
                "Построен weighted blend как разумный базовый ансамбль; stacking или bagging не добавлялись.",
            ],
            [
                "Не подбирать ансамбль на тесте",
                "Да",
                "Решение об ансамбле принималось по локальной validation, а не по Kaggle test.",
            ],
            [
                "Проверить, дает ли ансамбль более стабильный результат",
                "Частично",
                "Blend лучший по mean, но по std более стабилен CatBoost, поэтому вывод по устойчивости неполный.",
            ],
        ],
        body_style=styles["table_small"],
        header_style=styles["table_header_small"],
        ),
        colWidths=[4.3 * cm, 1.8 * cm, 9.5 * cm],
    )
    _style_table(hypothesis_table, center_numeric=False)
    story.append(hypothesis_table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "Таким образом, проект честно закрывает основную логику гипотезы, но в отчете отдельно зафиксировано, какие пункты "
            "были выполнены полностью, а какие были адаптированы под ограничение по вычислительным ресурсам.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("8. Анализ ошибок", styles["heading"]))
    story.append(
        Paragraph(
            "Финальный blend лучше всего работает на более ровных и предсказуемых семействах товаров и заметно хуже там, "
            "где продажи редкие, сильно зависят от промоакций или имеют выраженные разрывы по истории. Это типичное поведение "
            "для retail forecasting и важный аргумент в пользу того, что часть остаточной ошибки связана не с одной моделью, "
            "а с самой структурой ряда.",
            styles["body"],
        )
    )
    story.append(Image(str(figures["family"]), width=16.2 * cm, height=10.0 * cm))
    story.append(Spacer(1, 0.2 * cm))
    perish_table = Table(
        [["Сегмент", "Weighted RMSLE", "Строк"]] +
        [
            [row.segment, f"{row.weighted_rmsle:.6f}", f"{int(row.rows):,}"]
            for row in context.perishable_summary.itertuples()
        ],
        colWidths=[5.0 * cm, 4.5 * cm, 3.5 * cm],
    )
    _style_table(perish_table)
    story.append(perish_table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "Интересно, что perishables в этом run не оказались самым проблемным сегментом по weighted RMSLE. Это можно трактовать "
            "как косвенное подтверждение того, что промо и календарные признаки действительно полезны, особенно когда поведение "
            "ряда сильнее привязано к событиям и сезонности.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("9. Kaggle результаты и воспроизводимость", styles["heading"]))
    story.append(
        Paragraph(
            "На полном тестовом домене были построены и отправлены три submission: CatBoost hybrid, NHITS hybrid и финальный "
            "Blend hybrid. Все три файла валидны, имеют правильное число строк и совпадающий порядок id.",
            styles["body"],
        )
    )
    submission_table = Table(
        [["Файл", "Ref", "Public", "Private", "Статус"]] +
        [
            [row.file, str(row.submission_ref), f"{row.public_score:.5f}", f"{row.private_score:.5f}", row.status]
            for row in context.submissions.itertuples()
        ],
        colWidths=[5.0 * cm, 2.3 * cm, 2.8 * cm, 2.8 * cm, 2.5 * cm],
    )
    _style_table(submission_table)
    story.append(submission_table)
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "Лучшей submission стала submission.csv с Kaggle ref 51034834 и quality 1.00576 на public leaderboard. "
            "Результаты Kaggle согласуются с локальной validation: blend снова оказался немного лучше двух отдельных моделей.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "С точки зрения воспроизводимости проект устроен как нормальный исследовательский репозиторий: есть README, requirements, "
            "configs, src, results, фиксированный CLI, сохраненные CV predictions, сохраненные итоговые модели и PDF отчет. "
            "Ключевой путь запуска выглядит так: download -> prepare -> build-research-subset -> train-baselines -> train-catboost "
            "-> train-nhits -> evaluate -> build-hybrid-submission -> submit -> build-report.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("10. Выводы", styles["heading"]))
    story.append(
        Paragraph(
            "Работа показала, что для Favorita глобальные модели с экзогенными признаками уверенно превосходят обязательные "
            "статистические бейзлайны. Из двух отдельных глобальных моделей более сильной по среднему качеству оказалась NHITS, "
            "но CatBoost дал более стабильное поведение между окнами валидации.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Ансамбль CatBoost и NHITS дал лучший средний результат и на локальной валидации, и на Kaggle, поэтому основная часть "
            "гипотезы про пользу ансамблирования подтверждается. Однако по устойчивости вывод более аккуратный: минимальный разброс "
            "между окнами показал CatBoost, а не blend. Поэтому корректный итоговый вывод звучит так: ансамбль улучшает среднее "
            "качество, но не обязательно является самым стабильным решением.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Ограничение работы тоже важно проговорить честно. Сравнение тяжелых ML и DL моделей проводилось на representative "
            "research subset, а не на всех 210,654 рядах, а более сложный ансамбль уровня stacking не добавлялся. При этом сама "
            "competition task была закрыта полностью: полный датасет подготовлен, полный submission сформирован, Kaggle results "
            "получены, код воспроизводим, а отчет фиксирует как сильные стороны эксперимента, так и его ограничения.",
            styles["body"],
        )
    )

    story.append(Paragraph("11. Соответствие критериям и ограничения", styles["heading"]))
    coverage_table = Table(
        _table_paragraphs(
        [
            ["Критерий", "Как он закрыт в этом проекте"],
            ["Постановка задачи и методология", "Задача, гипотеза, validation и metric protocol описаны явно."],
            ["Корректность экспериментов", "Есть rolling-origin, единая метрика, честное сравнение по одним и тем же окнам."],
            ["Полнота", "Есть 4 обязательных бейзлайна, 1 ML, 1 DL, экзогенные признаки и Kaggle submission."],
            ["Анализ результатов", "Есть mean, std по окнам, Kaggle results и error analysis."],
            ["Воспроизводимость", "Есть README, configs, src, results, CLI и PDF report."],
        ],
        body_style=styles["table"],
        header_style=styles["table_header"],
        ),
        colWidths=[5.0 * cm, 10.3 * cm],
    )
    _style_table(coverage_table, center_numeric=False)
    story.append(coverage_table)
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "Главное ограничение осталось прежним: тяжелые модели сравнивались на representative subset, а не на полном домене, "
            "потому что именно такой bounded practical run был реалистичен на доступном железе. Это ограничение явно отражено и "
            "в отчете, и в самом выборе формулировок выводов.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Если развивать работу дальше, логичными шагами будут строгий MIMO для CatBoost, stacking с inner-CV для подбора весов "
            "ансамбля, более длинный тюнинг NHITS и явное использование oil и transactions как дополнительных сигналов.",
            styles["body"],
        )
    )

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)


def _style_table(table: Table, center_numeric: bool = True) -> None:
    align_rule = ("ALIGN", (1, 1), (-1, -1), "CENTER") if center_numeric else ("ALIGN", (0, 0), (-1, -1), "LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d0")),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT_REGULAR),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                align_rule,
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#edf2f7")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )


def _table_paragraphs(rows: list[list[str]], body_style: ParagraphStyle, header_style: ParagraphStyle) -> list[list[Paragraph]]:
    data: list[list[Paragraph]] = []
    for idx, row in enumerate(rows):
        style = header_style if idx == 0 else body_style
        data.append([Paragraph(str(cell), style) for cell in row])
    return data


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCustom",
            parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#12324a"),
            spaceAfter=12,
        ),
        "heading": ParagraphStyle(
            "HeadingCustom",
            parent=base["Heading2"],
            fontName=FONT_BOLD,
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#12324a"),
            spaceBefore=8,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["BodyText"],
            fontName=FONT_REGULAR,
            fontSize=10,
            leading=14,
            spaceAfter=6,
        ),
        "table": ParagraphStyle(
            "TableCustom",
            parent=base["BodyText"],
            fontName=FONT_REGULAR,
            fontSize=8.5,
            leading=10.2,
            spaceAfter=0,
        ),
        "table_header": ParagraphStyle(
            "TableHeaderCustom",
            parent=base["BodyText"],
            fontName=FONT_BOLD,
            fontSize=8.5,
            leading=10.2,
            textColor=colors.white,
            spaceAfter=0,
        ),
        "table_small": ParagraphStyle(
            "TableSmallCustom",
            parent=base["BodyText"],
            fontName=FONT_REGULAR,
            fontSize=7.2,
            leading=8.6,
            spaceAfter=0,
        ),
        "table_header_small": ParagraphStyle(
            "TableHeaderSmallCustom",
            parent=base["BodyText"],
            fontName=FONT_BOLD,
            fontSize=7.2,
            leading=8.6,
            textColor=colors.white,
            spaceAfter=0,
        ),
    }


def _page_footer(canvas, doc) -> None:
    page_number = canvas.getPageNumber()
    canvas.setFont(FONT_REGULAR, 9)
    canvas.setFillColor(colors.HexColor("#5f6b7a"))
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Стр. {page_number}")
