import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from preprocessing import RAW_COLUMNS, clean_cars, make_features

MODEL_PATH = Path(__file__).with_name("car_price_model.pickle")


@st.cache_resource
def load_artifact():
    with MODEL_PATH.open("rb") as source:
        return pickle.load(source)


def predict(raw_data, model_artifact):
    if raw_data.empty:
        raise ValueError("Добавьте хотя бы одну строку с данными.")
    missing = [column for column in RAW_COLUMNS if column not in raw_data]
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки {', '.join(missing)}.")

    cars = clean_cars(raw_data)
    if cars[["year", "km_driven"]].isna().any().any():
        raise ValueError("Проверьте, что у всех машин год выпуска и пробег заданы числами.")
    if cars["km_driven"].lt(0).any():
        raise ValueError("Пробег должен быть неотрицательным.")

    features = make_features(cars, model_artifact["feature_mode"])
    return model_artifact["pipeline"].predict(features)


st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")
st.title("Оценка стоимости автомобиля")
artifact = load_artifact()

input_tab, charts_tab, coefficients_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])
with input_tab:
    batch = st.radio("Способ ввода", ["Один автомобиль", "CSV с объявлениями"], horizontal=True)
    if batch == "CSV с объявлениями":
        example = pd.DataFrame(artifact["sample"], columns=RAW_COLUMNS)
        st.download_button(
            "Скачать пример CSV",
            data=example.to_csv(index=False),
            file_name="cars_example.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Загрузите CSV с запятыми в качестве разделителя", type="csv")
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                result = raw.assign(predicted_price_INR=predict(raw, artifact).round(0))
            except (ValueError, UnicodeError) as error:
                st.error(str(error))
            else:
                st.dataframe(result, hide_index=True)
                st.download_button(
                    "Скачать прогнозы",
                    data=result.to_csv(index=False),
                    file_name="predictions.csv",
                    mime="text/csv",
                )
    else:
        with st.form("one_car"):
            left, right = st.columns(2)
            with left:
                name = st.text_input("Марка, модель и комплектация", value="Maruti Swift VXI")
                year = st.number_input("Год выпуска", min_value=1900, max_value=2100, value=2015)
                km_driven = st.number_input("Пробег, км", min_value=0, value=60_000, step=1_000)
                fuel = st.selectbox("Топливо", ["Petrol", "Diesel", "CNG", "LPG"])
                seller_type = st.selectbox("Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"])
                transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
            with right:
                owner = st.selectbox(
                    "Владелец", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]
                )
                mileage = st.text_input("Расход в формате датасета", value="20.0 kmpl")
                engine = st.text_input("Объём двигателя", value="1197 CC")
                max_power = st.text_input("Максимальная мощность", value="83 bhp")
                torque = st.text_input("Момент и обороты", value="115 Nm at 4000 rpm")
                seats = st.number_input("Число мест", min_value=1, max_value=20, value=5)
            if st.form_submit_button("Рассчитать цену"):
                values = [
                    name, year, km_driven, fuel, seller_type, transmission, owner,
                    mileage, engine, max_power, torque, seats,
                ]
                prediction = predict(pd.DataFrame([values], columns=RAW_COLUMNS), artifact)[0]
                st.metric("Прогноз цены", f"{prediction:,.0f} ₹")

with charts_tab:
    st.caption("Тренировочная выборка после удаления повторов")
    left, right = st.columns(2)
    for column, key, label in [
        (left, "price", "Распределение цены, INR"),
        (right, "km", "Распределение пробега, км"),
    ]:
        with column:
            histogram = pd.DataFrame(artifact["eda"][key])
            chart = alt.Chart(histogram).mark_bar().encode(
                x=alt.X("Интервал:N", sort=histogram["Интервал"].tolist(), title=label),
                y=alt.Y("Объявлений:Q"),
                tooltip=["Интервал:N", "Объявлений:Q"],
            )
            st.altair_chart(chart)
    annual = pd.Series(artifact["eda"]["by_year"], name="Медианная цена, INR")
    annual.index.name = "Год выпуска"
    st.line_chart(annual)

with coefficients_tab:
    weights = pd.Series(artifact["coefficients"], name="Коэффициент")
    weights = weights.sort_values(key=abs, ascending=False).head(18).rename_axis("Признак")
    chart = alt.Chart(weights.reset_index()).mark_bar().encode(
        y=alt.Y("Признак:N", sort=weights.index.tolist()),
        x=alt.X("Коэффициент:Q"),
        color=alt.condition(alt.datum["Коэффициент"] >= 0, alt.value("#23717c"), alt.value("#b04e46")),
        tooltip=["Признак:N", "Коэффициент:Q"],
    )
    st.altair_chart(chart)
    scale = "логарифма цены" if artifact["log_target"] else "цены в INR"
    st.caption(
        f"{artifact['model_label']}. Коэффициенты в шкале {scale}. Числовые признаки "
        "стандартизованы, веса категорий измеряются относительно базовой категории."
    )
