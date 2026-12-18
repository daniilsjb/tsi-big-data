"""One alert on its own page, opened from a list or from a linked alert outside the queue."""

import streamlit as st

from aml.dashboard import store, ui
from aml.dashboard.views import account, check, controls, detail

BACK = {"queue": "My queue", "alerts": "All alerts", "decisions": "Decisions"}


def page() -> None:
    table = store.alerts()
    wanted = st.query_params.get("id", "")

    if not wanted.isdecimal() or int(wanted) not in table.index:
        ui.page_header("Alert")
        ui.view(ui.empty("search_off", "There is no such alert", "Check its ID, or find it in the list."), "missing")
        st.page_link(store.page("alerts"), label="Go to all alerts", icon=":material/arrow_back:")
        return

    st.set_page_config(page_title=f"Alert {wanted} - Headwater")
    alert = table.loc[int(wanted)]
    loaded = detail.load(alert)  # Before anything is drawn, so that the page never mixes two alerts

    came_from = st.session_state.get("came_from", "alerts")
    with st.container(key="crumbs", horizontal=True, vertical_alignment="center", gap="small"):
        st.page_link(store.page(came_from), label=f"Back to {BACK[came_from].lower()}", icon=":material/arrow_back:")
        st.html(f'<h1 class="sr">Alert {wanted}</h1><p class="quiet">{_place(alert)}</p>')

    with st.container(key="alert-page", gap="small"):
        ui.view(detail.html(alert, loaded), "detail-view", on_action)
        controls.decision_bar(alert, lambda decided: None)

    account.drawer()


def on_action(act: str, arg: str) -> None:
    if act == "account":
        store.open_account(int(arg))
    elif act == "check":
        check.start_from(int(arg))
    else:
        store.visit(int(arg), back=st.session_state.get("came_from", "alerts"))


def _place(alert) -> str:
    return f"In the queue of desk {alert['desk']}" if alert["desk"] else "Over the team's capacity, so no desk has it"
