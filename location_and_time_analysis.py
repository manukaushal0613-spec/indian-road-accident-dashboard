from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from theme import apply_filters, apply_theme, render_chart, render_sidebar_controls, show_empty_state


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CLEANED_INDIAN_ROAD_ACCIDENT_PROJECT.csv"
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["month_name"] = df["date"].dt.month_name()
    df["day_of_week"] = pd.Categorical(df["day_of_week"], categories=WEEKDAY_ORDER, ordered=True)
    df["day_of_week_label"] = df["day_of_week"].astype(str)

    raw_times = df["time"].astype(str).str.strip()
    cleaned_times = raw_times.str.split().str[-1]
    cleaned_times = cleaned_times.where(cleaned_times.str.len() >= 5, raw_times)
    parsed_times = pd.to_datetime(cleaned_times, format="%H:%M:%S", errors="coerce")
    if parsed_times.isna().all():
        parsed_times = pd.to_datetime(cleaned_times, format="%H:%M", errors="coerce")
    df["time_corrected"] = parsed_times
    df["hour_of_day"] = parsed_times.dt.hour.fillna(0).astype(int)
    return df


@st.cache_data
def get_location_metrics(df: pd.DataFrame) -> dict:
    return {
        "total_accidents": int(len(df)),
        "fatal_accidents": int((df["accident_severity"] == "fatal").sum()),
        "average_casualties": float(df["casualties"].mean()),
        "cities_represented": int(df["city"].nunique()),
    }


@st.cache_data
def get_city_state_counts(df: pd.DataFrame, selected_state: str | None = None) -> pd.DataFrame:
    filtered = df if not selected_state or selected_state == "All states" else df[df["state"] == selected_state]
    city_state = (
        filtered.groupby(["state", "city"], dropna=False)
        .size()
        .reset_index(name="accidents")
    )
    return city_state.sort_values(["state", "accidents"], ascending=[True, False]).reset_index(drop=True)


@st.cache_data
def get_road_type_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["road_type"].value_counts().reset_index()
    counts.columns = ["road_type", "accidents"]
    return counts.sort_values("accidents", ascending=False).reset_index(drop=True)


@st.cache_data
def get_hour_counts(df: pd.DataFrame) -> pd.DataFrame:
    hourly = (
        df["hour_of_day"].value_counts().reindex(range(24), fill_value=0).rename_axis("hour").reset_index(name="accidents").sort_values("hour")
    )
    hourly["hour_label"] = hourly["hour"].map(lambda h: f"{h:02d}:00")
    return hourly


@st.cache_data
def get_weekday_month_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    heatmap_df = (
        df.groupby(["day_of_week_label", "month_name"], as_index=False)
        .size()
        .rename(columns={"size": "accidents"})
    )
    pivot = heatmap_df.pivot(index="day_of_week_label", columns="month_name", values="accidents")
    pivot = pivot.reindex(index=WEEKDAY_ORDER, columns=MONTH_ORDER, fill_value=0)
    return pivot.fillna(0)


def add_custom_css() -> None:
    apply_theme()


def render_kpi_cards(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(label=label, value=value)
            st.markdown("</div>", unsafe_allow_html=True)


def render_location_time_page(df: pd.DataFrame | None = None) -> None:
    if df is None:
        df = load_data(DATA_PATH)

    metrics = get_location_metrics(df)
    st.title("Page 2: Location & Time Analysis")
    st.caption("Spatial and temporal distribution of road accidents")
    render_kpi_cards(
        [
            ("Total Accidents", f"{metrics['total_accidents']:,}"),
            ("Fatal Accidents", f"{metrics['fatal_accidents']:,}"),
            ("Average Casualties per Accident", f"{metrics['average_casualties']:.2f}"),
            ("Cities Represented", f"{metrics['cities_represented']:,}"),
        ]
    )

    st.markdown("---")
    st.subheader("Accident Locations")
    map_df = df[["latitude", "longitude", "city", "state", "accident_severity", "casualties"]].copy().dropna(subset=["latitude", "longitude"])
    location_fig = px.scatter_map(
        map_df,
        lat="latitude",
        lon="longitude",
        color="accident_severity",
        size="casualties",
        hover_name="city",
        hover_data={"state": True, "casualties": True, "accident_severity": True},
        title="Accident Locations",
        color_discrete_sequence=px.colors.qualitative.Set2,
        size_max=18,
        zoom=3.5,
    )
    location_fig.update_layout(
        map_style="open-street-map",
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="white",
        legend_title_text="Severity",
    )
    render_chart(location_fig)

    st.markdown("---")
    st.subheader("Accidents by City and State")
    state_options = ["All states", *sorted(df["state"].dropna().unique())]
    selected_state = st.selectbox("Drill from State to City", state_options)
    city_state_counts = get_city_state_counts(df, selected_state)

    if selected_state == "All states":
        chart_df = city_state_counts.nlargest(15, "accidents")
        chart_title = "Accidents by City and State (Top 15)"
        city_chart = px.bar(
            chart_df,
            x="accidents",
            y="city",
            color="state",
            orientation="h",
            hover_data=["state"],
            title=chart_title,
        )
        city_chart.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Accident records",
            yaxis_title="City",
            legend_title_text="State",
            margin=dict(l=10, r=10, t=30, b=10),
        )
    else:
        chart_df = city_state_counts.sort_values("accidents", ascending=False)
        city_chart = px.bar(
            chart_df,
            x="accidents",
            y="city",
            color="accidents",
            orientation="h",
            text_auto=True,
            title=f"Accidents by City in {selected_state}",
        )
        city_chart.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Accident records",
            yaxis_title="City",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
    render_chart(city_chart)

    heatmap = get_weekday_month_heatmap(df)
    st.subheader("Accident Count by Weekday and Month")
    heatmap_fig = px.imshow(
        heatmap,
        labels=dict(x="Month", y="Weekday", color="Accident Count"),
        x=heatmap.columns,
        y=heatmap.index,
        color_continuous_scale="YlGnBu",
        title="Accident Count by Weekday and Month",
    )
    heatmap_fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    render_chart(heatmap_fig)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Accidents by Road Type")
        road_counts = get_road_type_counts(df)
        road_fig = px.bar(
            road_counts,
            x="road_type",
            y="accidents",
            color="accidents",
            color_continuous_scale="Viridis",
            title="Accidents by Road Type",
        )
        road_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Road Type",
            yaxis_title="Accident records",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(road_fig)

    with col_right:
        st.subheader("Accidents by Hour")
        hour_counts = get_hour_counts(df)
        hour_fig = px.bar(
            hour_counts,
            x="hour_label",
            y="accidents",
            color="accidents",
            color_continuous_scale="Plasma",
            title="Accidents by Hour",
        )
        hour_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Hour of Day",
            yaxis_title="Accident records",
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        render_chart(hour_fig)


def main() -> None:
    st.set_page_config(page_title="Location & Time Analysis", layout="wide")
    df = load_data(DATA_PATH)
    filters = render_sidebar_controls(df)
    filtered_df = apply_filters(df, filters)
    if not show_empty_state(filtered_df):
        render_location_time_page(filtered_df)


if __name__ == "__main__":
    main()
