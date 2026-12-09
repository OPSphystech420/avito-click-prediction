"""Карта вклада срезов в ошибки ROC-AUC."""

import json

import matplotlib.pyplot as plt
import numpy as np

from slices import OUT, STATES


LABELS = (
    "Новое\nбез истории\nи показов",
    "Новое без истории\nс прошлыми\nпоказами",
    "Новое\nс историей",
    "Знакомое\nтовар впервые",
    "Знакомое\nтовар повторно",
)


def main():
    data = json.loads((OUT / "slices-official.json").read_text())
    values = np.zeros((len(STATES), len(STATES)))
    for cell in data["groups"]["state"]["pairs"]:
        values[STATES.index(cell["positive"]), STATES.index(cell["negative"])] = cell["error_share"] * 100
    assert np.isclose(values.sum(), 100)
    fig, axis = plt.subplots(figsize=(11.5, 8), layout="constrained")
    axis.imshow(values, cmap="Blues", vmin=0, vmax=values.max())
    ticks = np.arange(len(STATES))
    axis.set_xticks(ticks, LABELS)
    axis.set_yticks(ticks, LABELS)
    axis.set_xlabel("Срез показа без клика", labelpad=13)
    axis.set_ylabel("Срез показа с кликом", labelpad=13)
    axis.set_title("Доля всех ошибок ранжирования на val, %", pad=18)
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        label = f"{value:.1f}".replace(".", ",")
        color = "white" if value >= .54 * values.max() else "#12304b"
        axis.text(col, row, label, ha="center", va="center", color=color, fontsize=14)
    axis.tick_params(length=0, labelsize=10)
    fig.savefig(OUT / "pair-loss.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
