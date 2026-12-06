"""Сглаженные статистики по товару и устройству, обучаемые на размеченных показах."""

import numpy as np
import pandas as pd


class PastRates:
    def __init__(self, strength, interactions=False, recency=None):
        if strength <= 0:
            raise ValueError("Вес сглаживания должен быть положительным.")
        self.strength = strength
        self.recency = recency
        self.groups = [("item_id",), ("user_id",)]
        if interactions:
            self.groups.extend([("user_id", "item_id"), ("user_id", "category")])
        self.tables = {}

    def fit(self, keys, target):
        if not keys.index.equals(target.index):
            raise ValueError("Порядок меток не совпадает с row_id.")
        if self.recency:
            time = keys["day_index"].astype(int) * 24 + keys["hour"]
            self.snapshot_hour = int(time.max()) + 1 if len(time) else 0
        prior = (target.sum() + 1) / (len(target) + 2)
        for group in self.groups:
            name = "_".join(group)
            stats = target.groupby([keys[key] for key in group], observed=True, sort=False).agg(["sum", "count"])
            rate = (stats["sum"] + self.strength * prior) / (stats["count"] + self.strength)
            self.tables[group] = pd.DataFrame({
                f"{name}_log_shows": np.log1p(stats["count"]),
                f"{name}_click_lift": np.log(rate / (1 - rate)) - np.log(prior / (1 - prior)),
            }).astype("float32")
            if self.recency:
                self.tables[group]["last_hour"] = time.groupby(
                    [keys[key] for key in group], observed=True, sort=False
                ).max()
        return self

    def transform(self, keys):
        features = []
        for group, stats in self.tables.items():
            idx = keys[group[0]] if len(group) == 1 else pd.MultiIndex.from_frame(keys[list(group)])
            mapped = stats.reindex(idx).set_axis(keys.index)
            if self.recency:
                current_hour = self.snapshot_hour
                if self.recency == "event":
                    current_hour = keys["day_index"].astype(int) * 24 + keys["hour"]
                gap = current_hour - mapped.pop("last_hour")
                if gap.lt(0).any():
                    raise ValueError("В справочнике есть показы из будущего.")
                mapped["_".join(group) + "_log_hours_since"] = np.log1p(gap).fillna(-1)
            features.append(mapped.fillna(0))
        return pd.concat(features, axis=1)

    def fit_transform(self, keys, target, block_hours):
        if not 1 <= block_hours <= 24:
            raise ValueError("Размер временного блока должен быть от 1 до 24 часов.")
        block = (24 * keys["day_index"].astype(int) + keys["hour"]) // block_hours
        # Все строки сессии и запроса попадают в историю только после их последнего блока.
        session_end = block.groupby(keys["session_id"]).transform("max")
        request_end = block.groupby(keys["request_id"]).transform("max")
        ready = np.maximum(session_end, request_end)
        encoded = []
        for current in sorted(block.unique()):
            past = ready.lt(current)
            self.fit(keys.loc[past], target.loc[past])
            encoded.append(self.transform(keys.loc[block.eq(current)]))
        self.fit(keys, target)  # Для инференса таблицы фиксируются на всём fit.
        return pd.concat(encoded).reindex(keys.index)
