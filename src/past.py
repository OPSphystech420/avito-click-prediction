"""Сглаженные статистики по товару и устройству, обучаемые на размеченных показах."""

import numpy as np
import pandas as pd


def absolute_minute(keys):
    minute = (keys["day_index"].astype("int64") * 24 + keys["hour"]) * 60 + keys["minute"]
    if minute.isna().any():
        raise ValueError("Для временных признаков нужна минута каждого показа.")
    return minute


class PastRates:
    def __init__(self, strength, interactions=False, recency=None, lag_minutes=0, clicks=True):
        if strength <= 0:
            raise ValueError("Вес сглаживания должен быть положительным.")
        if lag_minutes < 0:
            raise ValueError("Задержка меток должна быть неотрицательной.")
        self.strength = strength
        self.recency = recency
        self.lag_minutes = lag_minutes
        self.clicks = clicks
        self.groups = [("item_id",), ("user_id",)]
        if interactions:
            self.groups.extend([("user_id", "item_id"), ("user_id", "category")])
        self.tables = {}

    def fit(self, keys, target, cutoff=None):
        if not keys.index.equals(target.index):
            raise ValueError("Порядок меток не совпадает с row_id.")
        minute = absolute_minute(keys)
        self.last_fit_minute = int(minute.max()) if len(keys) else None
        end = cutoff if cutoff is not None else (self.last_fit_minute or 0) + 1
        clicks = getattr(self, "clicks", True)
        if clicks:
            mature = minute.lt(end - getattr(self, "lag_minutes", 0))
            observed = target.loc[mature]
            prior = (observed.sum() + 1) / (len(observed) + 2)
        if self.recency:
            time = keys["day_index"].astype(int) * 24 + keys["hour"]
            self.snapshot_hour = int(time.max()) + 1 if len(time) else 0
        for group in self.groups:
            name = "_".join(group)
            counts = keys.groupby(list(group), observed=True, sort=False).size()
            columns = {f"{name}_log_shows": np.log1p(counts)}
            if clicks:
                stats = observed.groupby([keys.loc[mature, key] for key in group], observed=True, sort=False)
                stats = stats.agg(["sum", "count"]).reindex(counts.index, fill_value=0)
                rate = (stats["sum"] + self.strength * prior) / (stats["count"] + self.strength)
                columns[f"{name}_click_lift"] = np.log(rate / (1 - rate)) - np.log(prior / (1 - prior))
            self.tables[group] = pd.DataFrame(columns).astype("float32")
            if self.recency:
                self.tables[group]["last_hour"] = time.groupby(
                    [keys[key] for key in group], observed=True, sort=False
                ).max()
        return self

    def transform(self, keys):
        if not hasattr(self, "last_fit_minute"):
            raise ValueError("Для проверки времени переобучите модель с новым справочником.")
        if self.last_fit_minute is not None and absolute_minute(keys).le(self.last_fit_minute).any():
            raise ValueError("В справочнике есть показы из той же минуты или из будущего.")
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
        # Снимок для блока t строится только из показов до его начала.
        block = absolute_minute(keys) // (block_hours * 60)
        encoded = []
        for current in sorted(block.unique()):
            past = block.lt(current)
            self.fit(keys.loc[past], target.loc[past], cutoff=int(current) * block_hours * 60)
            encoded.append(self.transform(keys.loc[block.eq(current)]))
        self.fit(keys, target)  # Для инференса таблицы фиксируются на всём fit.
        return pd.concat(encoded).reindex(keys.index)
