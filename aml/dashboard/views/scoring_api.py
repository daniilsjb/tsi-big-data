"""Scoring API: what a payment system needs to connect, with a live status and a request to copy."""

from html import escape
import json

import pandas as pd

import streamlit as st

from aml.dashboard import api, data, ui, wording
from aml.dashboard.views import parts

ENDPOINTS = [  # Method, path, purpose, and whether it changes the account histories
    ("POST", "/score", "Score a payment and add it to the history of its accounts.", True),
    ("POST", "/score/batch", "The same for up to 10,000 payments, in time order.", True),
    ("POST", "/explain", "Score a payment with the reasons, and record nothing.", False),
    ("GET", "/health", "Status, alert threshold, and the time of the latest payment seen.", False),
]

RULES = [  # What the service expects, and what it leaves to the caller
    (
        "schedule",
        "Keep the time order",
        "A payment before the latest one seen, or more than 24 hours after it, gets status 409 and no score.",
    ),
    ("filter_1", "Send each payment once", "A repeat counts as a new payment and lowers the scores that follow it."),
    (
        "tag",
        "Check the IDs",
        "An unknown account counts as new, so a lost leading zero changes the score without a warning.",
    ),
    ("public", "Use one time zone", "Times carry no zone, so use the one of the payments that the service knows."),
    (
        "flag",
        "Act on the alerts",
        "The answer says whether a payment raises an alert. This prototype doesn't add it to the queue.",
    ),
    ("lock_open", "Limit the access", "The service has no sign-in, so only trusted systems should reach it."),
]

SHOWN = 2  # Contributions shown in the answer, which has one for every input of the model


def page() -> None:
    with ui.page_header("Scoring API", "Connect a payment system, and get a risk score for each payment."):
        st.link_button(
            "Full reference",
            f"{api.PUBLIC_URL}/docs",
            icon=":material/open_in_new:",
            help="The service's own documentation. It needs the internet, and /openapi.json has the same without it.",
        )

    status = api.health()
    if status is None:
        parts.offline("api")
        return

    ui.view(overview(status) + rules(), "api-overview")

    with st.container(key="api-try", gap="small"):
        st.html(
            '<h2>Try it</h2><p class="quiet">This request works as it is, and records nothing. '
            "A live system sends the same JSON to /score.</p>"
        )

        payment = {"timestamp": f"{pd.Timestamp(status['clock'] or '2022-09-09'):%Y-%m-%dT%H:%M:%S}", **api.EXAMPLE}
        language = st.segmented_control(
            "Language", ["curl", "Python"], default="curl", required=True, label_visibility="collapsed", key="language"
        )

        request, response = st.columns(2, gap="medium")
        with request:
            st.code(sample(payment, language), language=None, wrap_lines=True)
            if st.button("Send request", icon=":material/send:", type="primary"):
                st.session_state.reply = api.explain(payment)

        with response:
            _reply(st.session_state.get("reply"))

    with st.expander("What the names of the contributions mean"):
        st.html(feature_names())


def _reply(reply: dict | None) -> None:
    """Show what the service returned, with only the first contributions."""
    if reply is None:
        text = "Send the request to see what the service returns."
        ui.view(ui.empty("data_object", "The answer appears here", text), "reply-empty")
        return

    if "error" in reply:
        st.error(reply["error"], icon=":material/error:")
        return

    contributions = reply["contributions"]
    st.code(
        json.dumps({**reply, "contributions": contributions[:SHOWN]}, indent=2),
        language=None,
        wrap_lines=True,
    )

    st.html(f'<p class="quiet">The first {SHOWN} of {len(contributions)} contributions are shown.</p>')


def overview(status: dict) -> str:
    """Show the address, the live status, and the endpoints."""
    clock = wording.when(pd.Timestamp(status["clock"])) if status["clock"] else "No payments yet"
    figures = {
        "Alerts start at": f"{status['threshold']:.4f}",
        "Accounts known": f"{status['accounts']:,}",
        "Latest payment seen": clock,
    }

    return f"""
    <section class="card service">
      <div>
        <p class="live">{ui.icon("check_circle")}Running</p>
        <p class="address"><code>{escape(api.PUBLIC_URL)}</code></p>
      </div>
      {ui.figures(figures)}
    </section>
    <div class="card flush">
      <table class="table">
        <thead><tr><th>Method</th><th>Path</th><th>What it does</th><th>Effect</th></tr></thead>
        <tbody>{"".join(_endpoint(*endpoint) for endpoint in ENDPOINTS)}</tbody>
      </table>
    </div>"""


def rules() -> str:
    """List what to know before connecting a system."""
    items = "".join(
        f'<li>{ui.icon(symbol)}<div><b>{title}</b><p class="quiet">{text}</p></div></li>'
        for symbol, title, text in RULES
    )
    return f'<section class="card rules"><h3>Before you connect</h3><ul>{items}</ul></section>'


def feature_names() -> str:
    """Explain the names that the answers use, in the words of the rest of the app."""
    rows = "".join(
        f'<tr><td><code>{name}</code></td><td class="text">{label}</td></tr>'
        for name, label in data.FEATURE_LABELS.items()
    )
    return f'<table class="table"><thead><tr><th>Name</th><th>Meaning</th></tr></thead><tbody>{rows}</tbody></table>'


def _endpoint(method: str, path: str, purpose: str, writes: bool) -> str:
    return f"""
    <tr>
      <td><span class="method">{method}</span></td>
      <td><code>{path}</code></td>
      <td class="text">{purpose}</td>
      <td>{"Changes the history" if writes else "Read only"}</td>
    </tr>"""


def sample(payment: dict, language: str) -> str:
    """Write a request that works when it is pasted."""
    body = json.dumps(payment, indent=2)
    url = f"{api.PUBLIC_URL}/explain"

    if language == "Python":
        return f'import httpx\n\npayment = {body}\nreply = httpx.post("{url}", json=payment)\nprint(reply.json())'

    return f"curl -X POST {url} \\\n  -H 'Content-Type: application/json' \\\n  -d '{body}'"
