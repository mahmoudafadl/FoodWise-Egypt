
import sys
from pathlib import Path

import streamlit as st
import plotly.express as px

ROOT_DIR = Path(__file__).resolve().parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils import load_master_data

from src.simulator import (
    compare_scenarios,
    build_scenario_summary,
)

st.set_page_config(
    page_title="Price Forecast & What-If Simulator | FoodWise Egypt",
    layout="wide",
)

st.title("🔮 Price Forecast & What-If Simulator")
st.caption(
    "Explore how economic and climate changes affect food commodity features."
)

df = load_master_data()

if df.empty:
    st.warning(
        "Dataset not loaded. Please run python scripts/build_dataset.py."
    )

else:
    st.success(
        f"Loaded {len(df):,} records across "
        f"{df['filter_id'].nunique()} commodities."
    )

    st.subheader("1. Select a Food Commodity")

    commodity_ids = sorted(df["filter_id"].dropna().unique().tolist())

    selected_id = st.selectbox(
        "Choose commodity",
        commodity_ids,
    )

    commodity_df = df[df["filter_id"] == selected_id].copy()
    commodity_df = commodity_df.sort_values("date")

    latest_row = commodity_df.tail(1).copy()

    if latest_row.empty:
        st.warning("No records found for this commodity.")

    else:
        latest = latest_row.iloc[0]

        commodity_name = (
            latest["filter_en"]
            if "filter_en" in latest_row.columns
            else selected_id
        )

        st.write(f"**Selected commodity:** {commodity_name}")
        st.write(f"**Latest available date:** {latest['date'].date()}")

        if "price" in latest_row.columns:
            st.metric(
                "Latest Historical Price",
                f"{latest['price']:,.2f}",
            )

        st.divider()

        st.subheader("2. Configure Your What-If Scenario")

        st.info(
            "Adjust the following economic and climate factors "
            "to explore alternative scenarios."
        )

        with st.form("what_if_form"):

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 💵 Economic Factors")

                usd_change = st.slider(
                    "USD Sell Rate Change (%)",
                    -100.0, 100.0, 0.0, 1.0,
                )

                usd_buy_change = st.slider(
                    "USD Buy Rate Change (%)",
                    -100.0, 100.0, 0.0, 1.0,
                )

                usd_volatility_change = st.slider(
                    "USD Volatility Change (%)",
                    -100.0, 100.0, 0.0, 1.0,
                )

                usd_mom_change = st.slider(
                    "USD Momentum Change (%)",
                    -100.0, 100.0, 0.0, 1.0,
                )

                inflation_change = st.slider(
                    "Headline Inflation Change",
                    -20.0, 20.0, 0.0, 0.5,
                )

                core_inflation_change = st.slider(
                    "Core Inflation Change",
                    -20.0, 20.0, 0.0, 0.5,
                )

                deposit_change = st.slider(
                    "CBE Deposit Rate Change",
                    -20.0, 20.0, 0.0, 0.5,
                )

                lending_change = st.slider(
                    "CBE Lending Rate Change",
                    -20.0, 20.0, 0.0, 0.5,
                )

            with col2:
                st.markdown("#### 🌤️ Climate Factors")

                temperature_change = st.slider(
                    "Cairo Temperature Change (°C)",
                    -20.0, 20.0, 0.0, 0.5,
                )

                agro_temperature_change = st.slider(
                    "Agricultural Temperature Change (°C)",
                    -20.0, 20.0, 0.0, 0.5,
                )

            run_simulation = st.form_submit_button(
                "🚀 Run What-If Simulation",
                use_container_width=True,
            )

        if run_simulation:

            try:
                result = compare_scenarios(
                    latest_row,
                    usd_change_pct=usd_change,
                    usd_buy_change_pct=usd_buy_change,
                    usd_volatility_change_pct=usd_volatility_change,
                    usd_mom_change_pct=usd_mom_change,
                    inflation_change_pct=inflation_change,
                    core_inflation_change_pct=core_inflation_change,
                    deposit_rate_change=deposit_change,
                    lending_rate_change=lending_change,
                    temperature_change=temperature_change,
                    agro_temperature_change=agro_temperature_change,
                )

                summary = build_scenario_summary(
                    result["comparison"]
                )

                summary = summary[
                    summary["Change"].abs() > 0
                ]

                st.divider()
                st.subheader("3. Scenario Comparison")

                if summary.empty:
                    st.info("No changes were applied to the selected scenario.")

                else:
                    st.dataframe(
                        summary,
                        use_container_width=True,
                    )
                    st.subheader("📊 Scenario Impact Visualization")

                    chart_data = summary.reset_index()
                    chart_data = chart_data.rename(
                        columns={"index": "Feature"}
                    )

                    chart_data = chart_data.melt(
                        id_vars="Feature",
                        value_vars=[
                            "Original Value",
                            "Scenario Value",
                        ],
                        var_name="Scenario",
                        value_name="Value",
                    )

                    fig = px.bar(
                        chart_data,
                        x="Feature",
                        y="Value",
                        color="Scenario",
                        barmode="group",
                        title="Original vs Scenario Feature Values",
                        text_auto=".3f",
                    )

                    fig.update_layout(
                        xaxis_title="Economic & Climate Features",
                        yaxis_title="Value",
                        legend_title="Comparison",
                        template="plotly_dark",
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )

                    st.success(
                        "Scenario generated successfully. "
                        "Original dataset remains unchanged."
                    )

            except (ValueError, KeyError) as error:
                st.error(f"Unable to run scenario: {error}")

        st.divider()

        st.caption(
            "Note: This module currently simulates changes in input features. "
            "It does not generate a new ML price forecast yet. "
            "Forecasting model and SHAP integration will be connected "
            "when the trained model artifacts are available."
        )
