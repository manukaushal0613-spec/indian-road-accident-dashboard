from pathlib import Path

import streamlit as st

from conditions_and_contributing_factors import load_data as load_conditions_data, render_conditions_page
from location_and_time_analysis import load_data as load_location_data, render_location_time_page
from overview import load_data as load_overview_data, render_overview_page
from severity_and_casualty_analysis import load_data as load_severity_data, render_severity_page
from theme import apply_filters, render_sidebar_controls, show_empty_state


DATA_PATH = Path(__file__).resolve().parent / "CLEANED_INDIAN_ROAD_ACCIDENT_PROJECT.csv"


@st.cache_data
def load_all_data(path: Path):
    return {
        "overview": load_overview_data(path),
        "location": load_location_data(path),
        "conditions": load_conditions_data(path),
        "severity": load_severity_data(path),
    }


def main() -> None:
    st.set_page_config(page_title="Indian Road Accident Dashboard", layout="wide")
    data = load_all_data(DATA_PATH)
    pages = {
        "Overview": "overview",
        "Location & Time Analysis": "location",
        "Conditions & Contributing Factors": "conditions",
        "Severity & Casualty Analysis": "severity",
    }
    selected_page = st.sidebar.radio("Dashboard", list(pages))
    filters = render_sidebar_controls(data["overview"])
    filtered_data = {
        page_name: apply_filters(page_data, filters)
        for page_name, page_data in data.items()
    }

    page_key = pages[selected_page]
    if show_empty_state(filtered_data[page_key]):
        return

    renderers = {
        "overview": render_overview_page,
        "location": render_location_time_page,
        "conditions": render_conditions_page,
        "severity": render_severity_page,
    }
    renderers[page_key](filtered_data[page_key])


if __name__ == "__main__":
    main()
