from dataclasses import dataclass
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


THEMES = {
    "Light": {
        "background": "#f5f7fb",
        "surface": "#ffffff",
        "foreground": "#101828",
        "muted": "#475467",
        "border": "#e4e7ec",
        "sidebar": "#eef2f8",
        "plotly_template": "plotly_white",
    },
    "Dark": {
        "background": "#0e1117",
        "surface": "#161b22",
        "foreground": "#f0f6fc",
        "muted": "#a7b2c0",
        "border": "#30363d",
        "sidebar": "#161b22",
        "plotly_template": "plotly_dark",
    },
    "Ocean": {
        "background": "#eaf6f6",
        "surface": "#ffffff",
        "foreground": "#12343b",
        "muted": "#42666d",
        "border": "#c8e0e1",
        "sidebar": "#d8eeee",
        "plotly_template": "plotly_white",
    },
}


@dataclass(frozen=True)
class DashboardFilters:
    start_date: date
    end_date: date
    state: str
    cities: tuple[str, ...]
    severities: tuple[str, ...]
    weather: tuple[str, ...]


def apply_theme(theme_name: str | None = None) -> None:
    selected_theme = theme_name or st.session_state.get("dashboard_theme", "Light")
    theme = THEMES.get(selected_theme, THEMES["Light"])
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: {theme["background"]};
                color: {theme["foreground"]};
            }}
            [data-testid="stSidebar"] {{
                background: {theme["sidebar"]};
            }}
            [data-testid="stMetricLabel"] {{
                font-size: 0.85rem;
                color: {theme["muted"]};
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.8rem;
                font-weight: 700;
                color: {theme["foreground"]};
            }}
            .metric-card {{
                background: {theme["surface"]};
                border: 1px solid {theme["border"]};
                border-radius: 12px;
                padding: 1rem 1.25rem;
                box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_controls(df: pd.DataFrame) -> DashboardFilters:
    st.sidebar.selectbox("Theme", list(THEMES), key="dashboard_theme")
    apply_theme()
    st.sidebar.subheader("Slicers")

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    valid_dates = parsed_dates.dropna()
    if valid_dates.empty:
        start_date = end_date = date.today()
    else:
        start_date = valid_dates.min().date()
        end_date = valid_dates.max().date()

    selected_dates = st.sidebar.date_input(
        "Date range",
        value=(start_date, end_date),
        min_value=start_date,
        max_value=end_date,
        key="dashboard_date_range",
    )
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        selected_start = selected_dates[0] or start_date
        selected_end = selected_dates[1] or end_date
    else:
        selected_start = selected_end = selected_dates or start_date

    states = sorted(df["state"].dropna().astype(str).unique())
    state = st.sidebar.selectbox("State", ["All states", *states], key="dashboard_state")
    city_source = df if state == "All states" else df[df["state"].astype(str) == state]
    cities = sorted(city_source["city"].dropna().astype(str).unique())
    selected_cities = st.sidebar.multiselect("City (optional)", cities, key="dashboard_cities")

    severities = sorted(df["accident_severity"].dropna().astype(str).unique())
    selected_severities = st.sidebar.multiselect(
        "Accident severity (optional)", severities, key="dashboard_severities"
    )
    weather_options = sorted(df["weather"].dropna().astype(str).unique())
    selected_weather = st.sidebar.multiselect(
        "Weather (optional)", weather_options, key="dashboard_weather"
    )

    return DashboardFilters(
        start_date=selected_start,
        end_date=selected_end,
        state=state,
        cities=tuple(selected_cities),
        severities=tuple(selected_severities),
        weather=tuple(selected_weather),
    )


def apply_filters(df: pd.DataFrame, filters: DashboardFilters) -> pd.DataFrame:
    parsed_dates = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    date_mask = parsed_dates.between(
        pd.Timestamp(filters.start_date),
        pd.Timestamp(filters.end_date),
    )
    filtered = df.loc[date_mask].copy()

    if filters.state != "All states":
        filtered = filtered[filtered["state"].astype(str) == filters.state]
    if filters.cities:
        filtered = filtered[filtered["city"].astype(str).isin(filters.cities)]
    if filters.severities:
        filtered = filtered[filtered["accident_severity"].astype(str).isin(filters.severities)]
    if filters.weather:
        filtered = filtered[filtered["weather"].astype(str).isin(filters.weather)]
    return filtered


def render_chart(figure: go.Figure) -> None:
    selected_theme = st.session_state.get("dashboard_theme", "Light")
    theme = THEMES.get(selected_theme, THEMES["Light"])
    figure.update_layout(
        template=theme["plotly_template"],
        paper_bgcolor=theme["surface"],
        plot_bgcolor=theme["surface"],
        font=dict(color=theme["foreground"]),
    )
    st.plotly_chart(figure, width="stretch")


def show_empty_state(df: pd.DataFrame) -> bool:
    if df.empty:
        st.info("No accident records match the selected slicers.")
        return True
    return False
