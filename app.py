from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from preprocess import RAW, TARGET, infer

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Прогноз цены автомобиля', layout='wide')
st.title('Прогноз цены автомобиля')


@st.cache_data
def training_data():
    return pd.read_csv(ROOT / 'cars_train.csv')


@st.cache_resource
def model_bundle():
    with (ROOT / 'model.pickle').open('rb') as file:
        return pickle.load(file)


forecast, eda, weights = st.tabs(['Прогноз', 'Данные', 'Коэффициенты'])
train = training_data()
bundle = model_bundle()

with forecast:
    st.download_button('Скачать пример CSV',
                       train[RAW].head(3).to_csv(index=False),
                       'example.csv', 'text/csv')
    upload = st.file_uploader('Загрузите CSV с характеристиками автомобилей', type=['csv'])
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            frame['predicted_price'] = infer(frame, bundle).round(2)
            st.dataframe(frame)
            st.download_button('Скачать результат', frame.to_csv(index=False),
                               'predictions.csv', 'text/csv')
        except (ValueError, TypeError, pd.errors.ParserError) as error:
            st.error(str(error))

with eda:
    train = train.drop_duplicates(subset=RAW)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    axes[0].hist(train[TARGET], bins=40)
    axes[0].set(xlabel='Цена', ylabel='Число объявлений')
    train.groupby('year')[TARGET].median().plot(ax=axes[1], marker='.')
    axes[1].set(xlabel='Год выпуска', ylabel='Медианная цена')
    st.pyplot(fig)
    plt.close(fig)

with weights:
    transform, regression = bundle['model'].steps
    coefficients = pd.Series(regression[1].coef_, index=transform[1].get_feature_names_out())
    count = st.slider('Количество признаков', 5, min(30, len(coefficients)), 15)
    top = coefficients.loc[coefficients.abs().nlargest(count).index].sort_values()
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.barh(top.index, top.values, color=['#a34a36' if x < 0 else '#275e91' for x in top])
    ax.set_xlabel('Коэффициент модели')
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Числовые признаки стандартизованы. Категории сравниваются с базовой категорией.')

