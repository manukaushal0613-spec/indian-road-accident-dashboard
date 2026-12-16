from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from theme import apply_filters, apply_theme, render_chart, render_sidebar_controls, show_empty_state


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CLEANED_INDIAN_ROAD_ACCIDENT_PROJECT.csv"
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["day_of_week"] = pd.Categorical(df["day_of_week"], categories=WEEKDAY_ORDER, ordered=True)
    return df


@st.cache_data
def get_summary_metrics(df: pd.DataFrame) -> dict:
    total_accidents = int(len(df))
    total_casualties = int(df["casualties"].sum())
    fatal_accidents = int((df["accident_severity"] == "fatal").sum())
    fatal_share = (fatal_accidents / total_accidents) * 100
    return {
        "total_accidents": total_accidents,
        "total_casualties": total_casualties,
        "fatal_accidents": fatal_accidents,
        "fatal_share": fatal_share,
    }


@st.cache_data
def get_state_counts(df: pd.DataFrame) -> pd.DataFrame:
    state_counts = df["state"].value_counts().reset_index()
    state_counts.columns = ["state", "accidents"]
    return state_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_city_counts(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    city_counts = df["city"].value_counts().reset_index()
    city_counts.columns = ["city", "accidents"]
    return city_counts.head(top_n).sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_severity_counts(df: pd.DataFrame) -> pd.DataFrame:
    severity_counts = df["accident_severity"].value_counts().reset_index()
    severity_counts.columns = ["accident_severity", "accidents"]
    return severity_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("year_month", as_index=False)
        .size()
        .rename(columns={"size": "accidents"})
        .sort_values("year_month")
        .reset_index(drop=True)
    )


@st.cache_data
def get_weekday_counts(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df["day_of_week"]
        .value_counts()
        .reindex(WEEKDAY_ORDER, fill_value=0)
        .rename_axis("day_of_week")
        .reset_index(name="accidents")
    )


def add_custom_css() -> None:
    apply_theme()


def render_kpi_cards(metrics: dict) -> None:
    metric_list = [
        ("Total Accidents", f"{metrics['total_accidents']:,}"),
        ("Total Casualties", f"{metrics['total_casualties']:,}"),
        ("Fatal Accidents", f"{metrics['fatal_accidents']:,}"),
        ("Fatal Share", f"{metrics['fatal_share']:.1f}%"),
    ]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metric_list):
        with col:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(label=label, value=value)
            st.markdown("</div>", unsafe_allow_html=True)


def render_overview_page(df: pd.DataFrame | None = None) -> None:
    if df is None:
        df = load_data(DATA_PATH)

    metrics = get_summary_metrics(df)
    st.title("Page 1: Overview")
    st.caption("INDIAN ROAD ACCIDENT PROJECT SCENARIO")
    render_kpi_cards(metrics)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accidents by State")
        state_counts = get_state_counts(df)
        state_fig = px.bar(
            state_counts,
            x="accidents",
            y="state",
            orientation="h",
            color="accidents",
            color_continuous_scale="Blues",
            text_auto=True,
            title="Accidents by State",
        )
        state_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Accident records",
            yaxis_title="State",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(state_fig)

    with col2:
        st.subheader("Top Cities by Accidents")
        top_n = st.slider("Select top N cities", min_value=5, max_value=20, value=10, step=1)
        city_counts = get_city_counts(df, top_n)
        city_fig = px.bar(
            city_counts,
            x="accidents",
            y="city",
            orientation="h",
            color="accidents",
            color_continuous_scale="Tealgrn",
            text_auto=True,
            title=f"Top {top_n} Cities by Accidents",
        )
        city_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Accident records",
            yaxis_title="City",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(city_fig)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Accident Severity Mix")
        severity_counts = get_severity_counts(df)
        severity_fig = px.pie(
            severity_counts,
            names="accident_severity",
            values="accidents",
            title="Accident Severity Mix",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        severity_fig.update_traces(textinfo="percent+label")
        severity_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            legend_title_text="Severity",
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(severity_fig)

    with col4:
        st.subheader("Accident Trend by Month")
        trend_df = get_monthly_trend(df)
        trend_fig = px.line(
            trend_df,
            x="year_month",
            y="accidents",
            markers=True,
            title="Accident Trend by Month",
        )
        trend_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Year-Month",
            yaxis_title="Accident records",
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(trend_fig)

    st.subheader("Accidents by Day of Week")
    weekday_counts = get_weekday_counts(df)
    weekday_fig = px.bar(
        weekday_counts,
        x="day_of_week",
        y="accidents",
        color="accidents",
        color_continuous_scale="Viridis",
        title="Accidents by Day of Week",
    )
    weekday_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Day of Week",
        yaxis_title="Accident records",
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(weekday_fig)


def main() -> None:
    st.set_page_config(page_title="Indian Road Accident Overview", layout="wide")
    df = load_data(DATA_PATH)
    filters = render_sidebar_controls(df)
    filtered_df = apply_filters(df, filters)
    if not show_empty_state(filtered_df):
        render_overview_page(filtered_df)


if __name__ == "__main__":
    main()
