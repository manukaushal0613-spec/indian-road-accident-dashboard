from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from theme import apply_filters, apply_theme, render_chart, render_sidebar_controls, show_empty_state


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CLEANED_INDIAN_ROAD_ACCIDENT_PROJECT.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["traffic_signal_label"] = df["traffic_signal"].map({0: "No", 1: "Yes"})
    return df


@st.cache_data
def get_common_cause(df: pd.DataFrame) -> str:
    cause_counts = df["cause"].value_counts()
    return cause_counts.index[0]


@st.cache_data
def get_low_visibility_accidents(df: pd.DataFrame) -> int:
    return int((df["visibility"] == "low").sum())


@st.cache_data
def get_high_traffic_density_accidents(df: pd.DataFrame) -> int:
    return int((df["traffic_density"] == "high").sum())


@st.cache_data
def get_severity_by_cause(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["cause", "accident_severity"], as_index=False)
        .size()
        .rename(columns={"size": "accidents"})
        .sort_values(["cause", "accidents"], ascending=[True, False])
        .reset_index(drop=True)
    )


@st.cache_data
def get_weather_counts(df: pd.DataFrame) -> pd.DataFrame:
    weather_counts = df["weather"].value_counts().reset_index()
    weather_counts.columns = ["weather", "accidents"]
    return weather_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_visibility_counts(df: pd.DataFrame) -> pd.DataFrame:
    visibility_counts = df["visibility"].value_counts().reset_index()
    visibility_counts.columns = ["visibility", "accidents"]
    return visibility_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_severity_weather_visibility(df: pd.DataFrame) -> pd.DataFrame:
    fatal_major = df[df["accident_severity"].isin(["fatal", "major"])].copy()
    heatmap_df = (
        fatal_major.groupby(["weather", "visibility"], as_index=False)
        .size()
        .rename(columns={"size": "accidents"})
    )
    return heatmap_df


@st.cache_data
def get_signal_status_counts(df: pd.DataFrame) -> pd.DataFrame:
    signal_counts = df["traffic_signal_label"].value_counts().reset_index()
    signal_counts.columns = ["traffic_signal", "accidents"]
    return signal_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


def add_custom_css() -> None:
    apply_theme()


def render_kpi_cards(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(label=label, value=value)
            st.markdown("</div>", unsafe_allow_html=True)


def render_conditions_page(df: pd.DataFrame | None = None) -> None:
    if df is None:
        df = load_data(DATA_PATH)

    common_cause = get_common_cause(df)
    low_visibility = get_low_visibility_accidents(df)
    high_density = get_high_traffic_density_accidents(df)

    st.title("Page 3: Conditions & Contributing Factors")
    st.caption("Environmental and operational conditions linked to accident frequency")
    render_kpi_cards(
        [
            ("Most Common Recorded Cause", common_cause.title()),
            ("Accidents in Low Visibility", f"{low_visibility:,}"),
            ("Accidents in High Traffic Density", f"{high_density:,}"),
        ]
    )

    st.markdown("---")
    st.subheader("Severity by Recorded Cause")
    severity_by_cause = get_severity_by_cause(df)
    cause_fig = px.bar(
        severity_by_cause,
        x="cause",
        y="accidents",
        color="accident_severity",
        barmode="stack",
        title="Severity by Recorded Cause",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    cause_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Recorded Cause",
        yaxis_title="Accident records",
        legend_title_text="Severity",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(cause_fig)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accidents by Weather")
        weather_counts = get_weather_counts(df)
        weather_fig = px.bar(
            weather_counts,
            x="weather",
            y="accidents",
            color="accidents",
            color_continuous_scale="Blues",
            title="Accidents by Weather",
        )
        weather_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Weather",
            yaxis_title="Accident records",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(weather_fig)

    with col2:
        st.subheader("Accidents by Visibility")
        visibility_counts = get_visibility_counts(df)
        visibility_fig = px.bar(
            visibility_counts,
            x="visibility",
            y="accidents",
            color="accidents",
            color_continuous_scale="Viridis",
            title="Accidents by Visibility",
        )
        visibility_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Visibility",
            yaxis_title="Accident records",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(visibility_fig)

    st.subheader("Severity by Weather and Visibility")
    heatmap_df = get_severity_weather_visibility(df)
    pivot_df = heatmap_df.pivot(index="visibility", columns="weather", values="accidents").reindex(["low", "medium", "high"], columns=["clear", "rain", "fog"], fill_value=0)
    heatmap_fig = px.imshow(
        pivot_df,
        labels=dict(x="Weather", y="Visibility", color="Fatal/Major records"),
        x=pivot_df.columns,
        y=pivot_df.index,
        color_continuous_scale="YlOrRd",
        title="Severity by Weather and Visibility",
    )
    heatmap_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(heatmap_fig)

    st.subheader("Accidents by Traffic Signal Status")
    signal_counts = get_signal_status_counts(df)
    signal_fig = px.bar(
        signal_counts,
        x="traffic_signal",
        y="accidents",
        color="accidents",
        color_continuous_scale="Cividis",
        title="Accidents by Traffic Signal Status",
    )
    signal_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Traffic Signal",
        yaxis_title="Accident records",
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(signal_fig)


def main() -> None:
    st.set_page_config(page_title="Conditions & Contributing Factors", layout="wide")
    df = load_data(DATA_PATH)
    filters = render_sidebar_controls(df)
    filtered_df = apply_filters(df, filters)
    if not show_empty_state(filtered_df):
        render_conditions_page(filtered_df)


if __name__ == "__main__":
    main()
