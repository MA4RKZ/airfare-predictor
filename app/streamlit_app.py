import os

import requests
import streamlit as st
from dotenv import load_dotenv

from src.config import PURCHASE_WINDOW_LABELS

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")

WINDOW_OPTIONS = {v: k for k, v in PURCHASE_WINDOW_LABELS.items()}

st.set_page_config(
    page_title="FairFly - Airfare Predictor",
    page_icon="✈️",
    layout="centered",
)

st.title("✈️ FairFly - Airfare Predictor")
st.markdown(
    "Este sistema utiliza dados históricos de tarifas aéreas (BTS/DB1B) para "
    "estimar preços de passagens e sugerir a melhor janela de compra. "
    "As previsões são baseadas em padrões históricos e não refletem "
    "flutuações de preço em tempo real."
)

with st.form("prediction_form"):
    st.subheader("Parâmetros do Voo")

    col1, col2 = st.columns(2)
    with col1:
        apt_1 = st.text_input("Aeroporto de Origem (Apt_1)", value="JFK").upper()
        apt_2 = st.text_input("Aeroporto de Destino (Apt_2)", value="LAX").upper()
        mkt_carrier = st.text_input("Companhia Aérea (MktCarrier_1)", value="AA").upper()
        coupon_seg = st.number_input(
            "Segmentos (CouponSeg)", min_value=1, max_value=6, value=1
        )
    with col2:
        rp_month = st.slider("Mês do Relatório (RpMonth)", 1, 12, 6)
        sch_fl_mo = st.slider("Mês do Voo (SchFlMo_1)", 1, 12, 7)
        window_label = st.selectbox(
            "Janela de Compra (PurWinGrp)", options=list(WINDOW_OPTIONS.keys()), index=0
        )
        city_mkt_1 = st.number_input(
            "CityMktID_1", value=31703, help="Código numérico do mercado de origem"
        )
        city_mkt_2 = st.number_input(
            "CityMktID_2", value=32575, help="Código numérico do mercado de destino"
        )

    st.divider()

    col_pred, col_rec = st.columns(2)
    submitted_predict = col_pred.form_submit_button("🔮 Estimar Preço")
    submitted_recommend = col_rec.form_submit_button("💡 Recomendar Janela")

if submitted_predict or submitted_recommend:
    payload = {
        "RpMonth": rp_month,
        "SchFlMo_1": sch_fl_mo,
        "Apt_1": apt_1,
        "Apt_2": apt_2,
        "CityMktID_1": city_mkt_1,
        "CityMktID_2": city_mkt_2,
        "CouponSeg": coupon_seg,
        "MktCarrier_1": mkt_carrier,
        "PurWinGrp": WINDOW_OPTIONS[window_label],
    }

    if submitted_predict:
        with st.spinner("Consultando API..."):
            try:
                resp = requests.post(
                    f"{API_URL}/predict", json=payload, timeout=15
                )
                resp.raise_for_status()
                data = resp.json()
                st.success(
                    f"**Preço estimado:** US$ {data['estimated_price']:.2f}"
                )
                st.caption(data.get("note", ""))
            except requests.exceptions.ConnectionError:
                st.error(
                    f"Não foi possível conectar à API em {API_URL}. "
                    "Certifique-se de que a API está rodando."
                )
            except requests.exceptions.HTTPError as e:
                st.error(f"Erro da API: {e.response.text}")
            except Exception as e:
                st.error(f"Erro inesperado: {e}")

    if submitted_recommend:
        with st.spinner("Consultando API..."):
            try:
                resp = requests.post(
                    f"{API_URL}/recommend", json=payload, timeout=15
                )
                resp.raise_for_status()
                data = resp.json()

                st.subheader("Resultado da Recomendação")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Preço Atual",
                        f"US$ {data['current_estimated_price']:.2f}",
                    )
                with col2:
                    st.metric(
                        "Melhor Janela",
                        data["best_window"],
                    )
                with col3:
                    st.metric(
                        "Economia Estimada",
                        f"US$ {data['estimated_savings']:.2f}",
                    )

                st.info(data["recommendation"])
                st.caption(data.get("confidence_note", ""))
            except requests.exceptions.ConnectionError:
                st.error(
                    f"Não foi possível conectar à API em {API_URL}. "
                    "Certifique-se de que a API está rodando."
                )
            except requests.exceptions.HTTPError as e:
                st.error(f"Erro da API: {e.response.text}")
            except Exception as e:
                st.error(f"Erro inesperado: {e}")

st.divider()
st.caption(
    "FairFly — Projeto de TCC em Ciência da Computação. "
    "Dados: BTS/DB1B (2025)."
)
