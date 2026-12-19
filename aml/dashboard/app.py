"""Headwater, the analysts' dashboard of the alert triage system.

It reads the stored transactions, features, and scores, and calls the scoring API to check new
payments.

This script is the frame around every page: the style, the sidebar, and the routing. Streamlit
reruns it on every interaction, so every query result is cached in `store.py`.
"""

import streamlit as st

from aml.config import PROJ_ROOT
from aml.dashboard import data, store, ui
from aml.dashboard.views import alert, alerts, capacity, check, coverage, decisions, queue, scoring_api

# The sidebar: its sections, with the name, label, icon, and module of each page
MENU = {
    "Triage": [
        ("queue", "My queue", "inbox", queue),
        ("alerts", "All alerts", "table_rows", alerts),
        ("decisions", "Decisions", "fact_check", decisions),
        ("check", "Payment check", "calculate", check),
    ],
    "Oversight": [
        ("capacity", "Capacity", "groups", capacity),
        ("coverage", "Coverage", "target", coverage),
    ],
    "Systems": [("api", "Scoring API", "api", scoring_api)],
}

ABOUT = f"""
This is a prototype on **simulated data**: the payments of Sep 1-{store.TODAY} in 2022 from IBM's public AMLworld
dataset. No bank, account, or payment in it is real, and the app treats Sep {store.TODAY} as today.

A model scores every payment, and the risky ones become the alerts of {data.TEST_PERIOD}. The rule that splits
them between {data.DESKS} desks is real, but there is no sign-in, so anyone can open any desk. Decisions are shared
by everyone who has the app open, and are kept until it restarts.
"""


def main() -> None:
    st.set_page_config(
        page_title="Headwater",
        page_icon=str(ui.HERE / "static" / "icon.svg"),
        layout="wide",
        initial_sidebar_state="locked",
    )
    ui.style()

    missing = data.missing_files()
    if missing:
        names = ", ".join(path.relative_to(PROJ_ROOT).as_posix() for path in missing)
        text = f"Run the notebooks from 3.0 to 5.0, then reload this page. Still missing: {names}"
        ui.view(ui.empty("hourglass_empty", "No alerts yet", text), "no-scores")
        st.stop()

    current = st.navigation(_pages(), position="hidden")
    st.set_page_config(page_title=f"{current.title} - Headwater")

    queue.start_place()
    _jump()
    _sidebar(current)
    current.run()


def _pages() -> list:
    """Build the pages for this run. An alert's own page has no place in the sidebar."""
    pages = {
        name: st.Page(module.page, title=label, url_path=name, default=name == "queue")
        for items in MENU.values()
        for name, label, _, module in items
    }

    pages["alert"] = st.Page(alert.page, title="Alert", url_path="alert", visibility="hidden")
    st.session_state.pages = pages
    return list(pages.values())


def _jump() -> None:
    """Open the page that a callback asked for with `store.go`."""
    if "jump" in st.session_state:
        name, params = st.session_state.pop("jump")
        st.switch_page(store.page(name), query_params=params)


def _sidebar(current) -> None:
    with st.sidebar:
        waiting = queue.waiting()  # The stylesheet shows it beside "My queue"
        count = f'"{waiting}"' if waiting else "none"
        st.html(f"<style>:root{{--waiting:{count}}}</style>")

        keys = "on" if store.use_shortcuts() else "off"  # `view.js` reads and remembers it
        remember = f"{store.SHORTCUTS_COOKIE}={keys}"
        brand = f'<div class="brand" data-shortcuts="{keys}" data-remember="{remember}"><b>Headwater</b></div>'
        ui.view(brand, "brand")

        for section, items in MENU.items():
            with st.container(key=f"section-{section.lower()}", gap=None):
                st.html(f'<p class="section">{section}</p>')
                for name, label, symbol, _ in items:
                    here = "-here" if store.page(name) == current else ""
                    with st.container(key=f"menu-{name}{here}"):
                        st.page_link(store.page(name), label=label, icon=f":material/{symbol}:", width="stretch")

        with st.container(key="menu-foot", gap=None):
            if store.show_outcomes():
                st.html(f'<p class="outcomes-on">{ui.icon("science")}<span>True outcomes are shown</span></p>')

            if st.button("About", icon=":material/info:", type="tertiary", width="stretch"):
                store.close_account()  # One dialog at a time
                about()


@st.dialog("About Headwater", width="medium", on_dismiss="rerun")  # The page shows a changed switch at once
def about() -> None:
    """Say once what is real here and what is not."""
    st.markdown(ABOUT)

    st.toggle(
        "Use single keys in the queue",
        key="shortcuts_toggle",
        value=store.use_shortcuts(),
        on_change=lambda: st.session_state.update(shortcuts=st.session_state.shortcuts_toggle),
        help="J and K move to the next and the previous alert. L, D, and E decide, a number picks the reason, "
        "Z takes back the last decision, and U reopens an old one.",
    )

    st.toggle(
        "Show the true outcomes",
        key="outcomes_toggle",
        value=store.show_outcomes(),
        on_change=lambda: st.session_state.update(outcomes=st.session_state.outcomes_toggle),
        help="Only a simulation knows which payments are laundering. Use this to check the model, not the alerts.",
    )

    if st.button("Done", type="primary"):
        st.rerun()


if __name__ == "__main__":  # Streamlit runs the script as __main__; tests import it
    main()
