import os
from datetime import date, datetime, timedelta

import requests
import streamlit as st

from app.city_mapping import CITY_MAP, CITY_NAMES
from src.config import PURCHASE_WINDOW_LABELS

API_URL = os.getenv("API_URL", "http://localhost:8000")

LABEL_TO_CODE = {v: k for k, v in PURCHASE_WINDOW_LABELS.items()}

WINDOW_ORDER = ["21AP", "2290", "91UP"]

WINDOW_DESC = {
    "21AP": "até 21 dias antes do voo",
    "2290": "22–90 dias antes do voo",
    "91UP": "91+ dias antes do voo",
}


def get_feasible_codes(current_code: str) -> list[str]:
    idx = WINDOW_ORDER.index(current_code)
    return WINDOW_ORDER[: idx + 1]


def get_next_window(current_code: str) -> str | None:
    idx = WINDOW_ORDER.index(current_code)
    return WINDOW_ORDER[idx - 1] if idx > 0 else None


def fetch_price(p: dict) -> float:
    r = requests.post(f"{API_URL}/predict", json=p, timeout=15)
    r.raise_for_status()
    return r.json()["estimated_price"]


st.set_page_config(
    page_title="FairFly - Airfare Predictor",
    page_icon="✈️",
    layout="centered",
)

st.title("✈️ FairFly - Airfare Predictor")
st.markdown(
    "Informe a origem, o destino e a data do voo para obter uma estimativa "
    "de preço e a melhor janela de compra com base em dados históricos "
    "(BTS/DB1B)."
)

today = date.today()
default_flight = today + timedelta(days=60)
max_flight = today + timedelta(days=365)


def compute_purchase_window(flight_date: date) -> str:
    days_until = (flight_date - today).days
    if days_until <= 21:
        return "21AP"
    if days_until <= 90:
        return "2290"
    return "91UP"


with st.form("prediction_form"):
    st.subheader("Dados do Voo")

    col1, col2 = st.columns(2)
    with col1:
        origin_city = st.selectbox("Cidade de Origem", options=CITY_NAMES, index=0)
    with col2:
        dest_city = st.selectbox("Cidade de Destino", options=CITY_NAMES, index=1)

    flight_date = st.date_input(
        "Data do Voo",
        value=default_flight,
        min_value=today,
        max_value=max_flight,
        help="Selecione a data prevista para o voo."
    )

    with st.expander("Configurações avançadas"):
        mkt_carrier = st.text_input(
            "Companhia Aérea (código IATA)",
            value="AA",
            max_chars=5,
            help="Código IATA da companhia aérea (ex: AA, UA, DL)."
        ).upper()
        coupon_seg = st.number_input(
            "Segmentos",
            min_value=1,
            max_value=6,
            value=1,
            help="Número de trechos do voo (1 = voo direto)."
        )

    st.divider()

    col_pred, col_rec = st.columns(2)
    submitted_predict = col_pred.form_submit_button("🔮 Estimar Preço")
    submitted_recommend = col_rec.form_submit_button("💡 Recomendar Janela")

origin_info = CITY_MAP[origin_city]
dest_info = CITY_MAP[dest_city]
pur_win = compute_purchase_window(flight_date)

payload = {
    "RpMonth": datetime.now().month,
    "SchFlMo_1": flight_date.month,
    "Apt_1": origin_info["Apt_1"],
    "Apt_2": dest_info["Apt_1"],
    "CityMktID_1": origin_info["CityMktID_1"],
    "CityMktID_2": dest_info["CityMktID_1"],
    "CouponSeg": coupon_seg,
    "MktCarrier_1": mkt_carrier,
    "PurWinGrp": pur_win,
}

if submitted_predict:
    with st.spinner("Consultando API..."):
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            st.success(f"**Preço estimado:** US$ {data['estimated_price']:.2f}")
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
            resp = requests.post(f"{API_URL}/recommend", json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            st.subheader("Resultado da Recomendação")

            current_label = data["current_window"]
            current_price = data["current_estimated_price"]
            best_label = data["best_window"]
            best_price = data["best_estimated_price"]
            historical_savings = data["estimated_savings"]
            best_code = LABEL_TO_CODE.get(best_label)
            feasible_codes = get_feasible_codes(pur_win)
            best_is_feasible = best_code in feasible_codes

            # --- 1. Current window ---
            st.markdown(f"**Janela atual:** {WINDOW_DESC[pur_win]}")
            st.metric("Preço estimado na janela atual", f"US$ {current_price:.2f}")

            # --- 2. Historical best window (always shown) ---
            st.divider()
            st.markdown("### Histórico")
            if best_is_feasible:
                st.markdown(f"**Melhor janela histórica:** {best_label}")
            else:
                st.markdown(
                    f"**Melhor janela histórica:** {best_label} — "
                    "*já passou para esta data*"
                )
            st.metric("Preço na melhor janela histórica", f"US$ {best_price:.2f}")

            if not best_is_feasible:
                st.metric(
                    "Economia histórica não disponível",
                    f"US$ {historical_savings:.2f}",
                    help=(
                        "Valor que poderia ter sido economizado se a compra "
                        "tivesse sido feita na melhor janela histórica."
                    ),
                )

            # --- 3. Actionable recommendation ---
            st.divider()
            st.markdown("### Recomendação Acionável")

            if best_is_feasible:
                actionable_code = best_code
                actionable_price = best_price
                actionable_label = best_label
            else:
                actionable_code = None
                actionable_price = float("inf")
                for fc in feasible_codes:
                    p = {**payload, "PurWinGrp": fc}
                    price = fetch_price(p)
                    if price < actionable_price:
                        actionable_price = price
                        actionable_code = fc
                actionable_label = PURCHASE_WINDOW_LABELS[actionable_code]

            st.metric("Melhor janela acionável", actionable_label)

            # Compute next window info upfront (avoids duplicate API calls)
            next_code = get_next_window(pur_win) if pur_win == best_code and best_is_feasible else None
            next_price = None
            if next_code is not None:
                p = {**payload, "PurWinGrp": next_code}
                next_price = fetch_price(p)

            savings_label = "Economia estimada ao esperar"
            savings_value = 0.0
            savings_help = None

            if actionable_code != pur_win:
                savings_value = current_price - actionable_price
            elif next_price is not None:
                diff = next_price - current_price
                if diff > 5.0:
                    savings_label = "Economia estimada por comprar agora"
                    savings_value = diff
                elif diff < -5.0:
                    savings_label = "Economia estimada ao esperar"
                    savings_value = -diff
                else:
                    savings_label = "Diferença estimada"
                    savings_value = abs(diff)
                    savings_help = "Esperar não parece trazer economia relevante."
            else:
                savings_help = "Não há janela futura disponível para esperar."

            st.metric(savings_label, f"US$ {savings_value:.2f}", help=savings_help)

            # --- 4. Practical recommendation message ---
            if pur_win == best_code and best_is_feasible:
                if next_code is None:
                    rec_msg = (
                        "Recomendação prática: **comprar agora**, pois você já "
                        "está na melhor janela e não há janela futura disponível."
                    )
                else:
                    diff = next_price - current_price
                    if diff > 5.0:
                        rec_msg = (
                            f"Recomendação prática: **comprar agora**. "
                            f"A próxima janela ({PURCHASE_WINDOW_LABELS[next_code]}) "
                            f"é estimada em US$ {diff:.2f} mais cara. "
                            f"Comprar agora pode evitar esse custo adicional."
                        )
                    elif diff < -5.0:
                        savings_pct = -diff / current_price * 100 if current_price > 0 else 0
                        rec_msg = (
                            f"Recomendação prática: **aguardar até a janela de "
                            f"{PURCHASE_WINDOW_LABELS[next_code]}**, com economia "
                            f"estimada de US$ {-diff:.2f} ({savings_pct:.1f}%) "
                            f"em relação à janela atual."
                        )
                    else:
                        rec_msg = (
                            "Recomendação prática: **comprar agora**. A diferença "
                            "estimada entre janelas é pequena e não justifica esperar."
                        )
            else:
                actionable_savings = current_price - actionable_price if actionable_code != pur_win else 0
                if actionable_code == pur_win or actionable_savings < 1.0:
                    rec_msg = (
                        "Recomendação prática: **comprar agora**. O modelo não "
                        "encontrou economia relevante em esperar."
                    )
                else:
                    savings_pct = actionable_savings / current_price * 100 if current_price > 0 else 0
                    rec_msg = (
                        f"Recomendação prática: **aguardar até a janela de "
                        f"{actionable_label}**, com economia estimada de "
                        f"US$ {actionable_savings:.2f} ({savings_pct:.1f}%) "
                        f"em relação à janela atual."
                    )
            st.info(rec_msg)

            st.caption(
                "A melhor janela histórica pode já ter passado. "
                "A recomendação acionável considera apenas janelas ainda "
                "possíveis até a data do voo."
            )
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
    "Esta estimativa é baseada em dados históricos de 2025 (BTS/DB1B). "
    "Não é uma cotação em tempo real e não garante preços futuros."
)
