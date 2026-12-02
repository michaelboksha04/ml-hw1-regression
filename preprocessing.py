import re

import numpy as np
import pandas as pd

SEED = 42
TARGET = "selling_price"
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]
CATEGORICAL_COLUMNS = ["name", "fuel", "seller_type", "transmission", "owner"]
TUNABLE_NUMERIC = ["mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]
NUMBER = r"\d+(?:\.\d+)?"


def parse_torque(value):
    """Вернуть максимальный момент в Н·м и первые обороты, на которых он доступен."""
    if pd.isna(value):
        return np.nan, np.nan

    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(value).strip().lower())
    torque_match = re.match(NUMBER, text)
    if torque_match is None:
        return np.nan, np.nan

    torque = float(torque_match.group())
    if torque <= 0:
        return np.nan, np.nan
    # В записи 380Nm(38.7kgm) первое значение уже выражено в Н·м.
    if "kgm" in text and not re.search(r"\bnm\b|\d\s*nm\b", text):
        torque *= 9.80665

    # Для диапазона берём нижнюю границу, для записи x +/- y берём x.
    rpm_match = re.search(r"(?:@|\bat\b|/)\s*(" + NUMBER + ")", text)
    rpm = float(rpm_match.group(1)) if rpm_match else np.nan
    return torque, rpm


def clean_cars(frame):
    """Преобразовать поля объявления в числовые и унифицировать категории."""
    cars = frame.loc[:, RAW_COLUMNS].copy()
    for col in ["mileage", "engine", "max_power"]:
        values = cars[col].astype("string").str.extract(r"^\s*(" + NUMBER + ")", expand=False)
        cars[col] = pd.to_numeric(values, errors="coerce").astype(float)

    torque_and_rpm = pd.DataFrame(
        cars["torque"].map(parse_torque).tolist(),
        index=cars.index,
        columns=["torque", "max_torque_rpm"],
        dtype=float,
    )
    cars[torque_and_rpm.columns] = torque_and_rpm
    for col in ["year", "km_driven", "seats"]:
        cars[col] = pd.to_numeric(cars[col], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        values = cars[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        cars[col] = values.replace("", pd.NA).fillna("Неизвестно").astype(object)

    return cars


def make_features(cars, mode):
    """Сформировать вход модели из очищенных полей объявления."""
    features = cars.copy()
    if mode == "numeric":
        return features.drop(columns=CATEGORICAL_COLUMNS)

    names = features["name"].str.lower().str.split()
    features["name"] = names.str[0]
    features["seats"] = features["seats"].map(
        lambda value: str(int(value)) if pd.notna(value) else "Неизвестно"
    )
    if mode in {"ratios", "extended"}:
        age = (2020 - features["year"]).clip(lower=0)
        features["vehicle_age_squared"] = age**2
        features["horsepower_per_liter"] = (
            1000 * features["max_power"] / features["engine"].where(features["engine"] > 0)
        )
        features["log_km_driven"] = np.log1p(features["km_driven"].clip(lower=0))
        features["km_per_year"] = features["km_driven"] / (age + 1)
    if mode == "extended":
        features["model_family"] = names.str[:2].str.join(" ")
        features["trim"] = names.str.join(" ")
        features["power_squared"] = (features["max_power"] / 100) ** 2
        features["higher_ownership"] = features["owner"].isin(
            ["Third Owner", "Fourth & Above Owner"]
        ).astype(float)
        features["mileage_missing"] = features["mileage"].isna().astype(float)

    return features
