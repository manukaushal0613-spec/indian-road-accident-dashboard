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
    return df


@st.cache_data
def get_severity_counts(df: pd.DataFrame) -> pd.DataFrame:
    severity_counts = df["accident_severity"].value_counts().reset_index()
    severity_counts.columns = ["accident_severity", "accidents"]
    return severity_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_fatal_city_counts(df: pd.DataFrame) -> pd.DataFrame:
    fatal = df[df["accident_severity"] == "fatal"].groupby("city", as_index=False).size().rename(columns={"size": "fatal_accidents"})
    return fatal.sort_values("fatal_accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_severity_by_roadtype(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["road_type", "accident_severity"], as_index=False)
        .size()
        .rename(columns={"size": "accidents"})
        .sort_values(["road_type", "accidents"], ascending=[True, False])
        .reset_index(drop=True)
    )


@st.cache_data
def get_casualty_box_data(df: pd.DataFrame) -> pd.DataFrame:
    return df[["accident_severity", "casualties"]].copy()


@st.cache_data
def get_avg_casualties_by_cause(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("cause", as_index=False)["casualties"]
        .mean()
        .rename(columns={"casualties": "avg_casualties"})
        .sort_values("avg_casualties", ascending=False)
        .reset_index(drop=True)
    )


@st.cache_data
def get_vehicles_counts(df: pd.DataFrame) -> pd.DataFrame:
    vehicle_counts = df["vehicles_involved"].value_counts().reset_index()
    vehicle_counts.columns = ["vehicles_involved", "accidents"]
    return vehicle_counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_kpi_metrics(df: pd.DataFrame) -> dict:
    severity_order = ["fatal", "major", "minor"]
    count_map = df["accident_severity"].value_counts().to_dict()
    avg_casualties = round(float(df["casualties"].mean()), 2)
    return {
        "fatal": int(count_map.get("fatal", 0)),
        "major": int(count_map.get("major", 0)),
        "minor": int(count_map.get("minor", 0)),
        "avg_casualties": avg_casualties,
    }


def add_custom_css() -> None:
    apply_theme()


def render_kpi_cards(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(label=label, value=value)
            st.markdown("</div>", unsafe_allow_html=True)


def render_severity_page(df: pd.DataFrame | None = None) -> None:
    if df is None:
        df = load_data(DATA_PATH)

    metrics = get_kpi_metrics(df)
    st.title("Page 4: Severity & Casualty Analysis")
    st.caption("Fatality, severity, and casualty distribution across accident characteristics")
    render_kpi_cards(
        [
            ("Fatal Accidents", f"{metrics['fatal']:,}"),
            ("Major Accidents", f"{metrics['major']:,}"),
            ("Minor Accidents", f"{metrics['minor']:,}"),
            ("Average Casualties per Accident", f"{metrics['avg_casualties']:.2f}"),
        ]
    )

    st.markdown("---")
    st.subheader("Fatal Accidents by City")
    fatal_city = get_fatal_city_counts(df)
    fatal_fig = px.bar(
        fatal_city.head(15),
        x="fatal_accidents",
        y="city",
        orientation="h",
        color="fatal_accidents",
        color_continuous_scale="Reds",
        text_auto=True,
        title="Fatal Accidents by City",
    )
    fatal_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Fatal accident records",
        yaxis_title="City",
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(fatal_fig)

    st.subheader("Severity by Road Type")
    severity_road = get_severity_by_roadtype(df)
    road_severity_fig = px.bar(
        severity_road,
        x="road_type",
        y="accidents",
        color="accident_severity",
        barmode="stack",
        title="Severity by Road Type",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    road_severity_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Road Type",
        yaxis_title="Accident records",
        legend_title_text="Severity",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(road_severity_fig)

    st.subheader("Casualties by Severity")
    box_data = get_casualty_box_data(df)
    box_fig = px.box(
        box_data,
        x="accident_severity",
        y="casualties",
        color="accident_severity",
        points="outliers",
        title="Casualties by Severity",
        category_orders={"accident_severity": ["fatal", "major", "minor"]},
    )
    box_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Accident Severity",
        yaxis_title="Casualties",
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(box_fig)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Casualties by Recorded Cause")
        avg_cause = get_avg_casualties_by_cause(df)
        cause_avg_fig = px.bar(
            avg_cause,
            x="cause",
            y="avg_casualties",
            color="avg_casualties",
            color_continuous_scale="Turbo",
            title="Average Casualties by Recorded Cause",
        )
        cause_avg_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Recorded Cause",
            yaxis_title="Average casualties",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(cause_avg_fig)

    with col2:
        st.subheader("Accidents by Vehicles Involved")
        vehicle_counts = get_vehicles_counts(df)
        vehicle_fig = px.bar(
            vehicle_counts,
            x="vehicles_involved",
            y="accidents",
            color="accidents",
            color_continuous_scale="Sunset",
            title="Accidents by Vehicles Involved",
        )
        vehicle_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Vehicles involved",
            yaxis_title="Accident records",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(vehicle_fig)


def main() -> None:
    st.set_page_config(page_title="Severity & Casualty Analysis", layout="wide")
    df = load_data(DATA_PATH)
    filters = render_sidebar_controls(df)
    filtered_df = apply_filters(df, filters)
    if not show_empty_state(filtered_df):
        render_severity_page(filtered_df)


if __name__ == "__main__":
    main()
