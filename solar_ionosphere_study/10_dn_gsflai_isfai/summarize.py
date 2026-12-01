"""Build the pooled correlation figure and a concise numerical report."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from run_analysis import DRIVERS, INDICES, PRODUCTS

HERE = Path(__file__).resolve().parent
NAMES = dict(zip(INDICES, ["D/N", "Modified GSFLAI", "Modified ISFAI"]))


def main():
    stats = pd.read_csv(HERE / "statistics.csv")
    coverage = pd.read_csv(HERE / "coverage.csv")
    peaks = pd.read_csv(HERE / "peak_response.csv")
    curves = pd.read_csv(HERE / "cross_correlation.csv")
    assert not coverage.duplicated(["event", "product"]).any()
    assert stats.groupby(["event", "product"]).n_common.nunique().eq(1).all()
    for driver in DRIVERS:
        assert (stats[f"{driver}_n_at_max"].dropna() >= 20).all()
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for row, driver in enumerate(DRIVERS):
        for col, product in enumerate(PRODUCTS):
            ax = axes[row, col]
            for idx, color in zip(INDICES, ["#555555", "#2c6085", "#ae593b"]):
                group = curves[(curves.event == "pooled") & (curves["product"] == product)
                               & (curves.driver == driver) & (curves["index"] == idx)]
                ax.plot(group.lag_min, group.r, label=NAMES[idx], color=color)
            ax.axvline(0, color="0.75", lw=1)
            ax.set_title(product)
            if col == 0:
                ax.set_ylabel(f"{['GOES XRS-B', 'SEM 26–34 nm'][row]} · Pearson r")
            if row == 1:
                ax.set_xlabel("Лаг, мин")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "figures/pooled_correlations.png", dpi=150)
    plt.close(fig)

    lines = ["# Результаты", "",
             f"Исследованы **{coverage.event.nunique()} событий** и "
             f"число пар «событие–продукт»: **{len(coverage)}**. "
             "Это выборка доступных карт, а не пересчёт всего каталога C/M/X.", "",
             "## Объединённая корреляция", "",
             "В ячейках — максимум Pearson r / лаг в минутах. Все версии имеют общую "
             "временную опору в пределах каждой пары продукт–канал.", "",
             "| Продукт | Индекс | Общих минут | GOES XRS-B | SEM 26–34 нм | Синхронное R² |",
             "|---|---|---:|---:|---:|---:|"]
    for product in PRODUCTS:
        for _, row in stats[(stats.event == "pooled") & (stats["product"] == product)].iterrows():
            def fmt(driver):
                r, lag = row[f"{driver}_rmax"], row[f"{driver}_lag"]
                return f"{r:.3f} / {lag:+.0f}" if pd.notna(r) else "—"
            score = f"{row.reg_r2:.3f}" if pd.notna(row.reg_r2) else "—"
            lines.append(f"| {product} | {NAMES[row['index']]} | {row.n_common} | "
                         f"{fmt('xray')} | {fmt('euv')} | {score} |")
    lines += ["", "![Корреляции на общей выборке](figures/pooled_correlations.png)", "",
              "## Фон и максимумы", "",
              f"Из {len(peaks)} строк с однозначным соответствием каталогу "
              f"{peaks.peak_minus_background.notna().sum()} имеют вычислимую разность пик–фон; "
              f"в {int((peaks.complete_background & peaks.complete_response).sum())} строках "
              "границы карт покрывают оба окна. Таблица не заменяет проверку внутренних пропусков.", "",
              "Максимум по лагу — описательная величина, а не проверка значимости; "
              "результаты, достигаемые на ±10 мин, ограничены диапазоном поиска. "
              "Синхронное R² не измеряет качество прогноза на новых событиях.", ""]
    (HERE / "RESULTS_RU.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
