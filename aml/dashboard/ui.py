"""The look of the app and the small pieces that every page is built from.

Pages write their own HTML where Streamlit has no fitting widget. `view` draws it and reports
clicks, and the stylesheets in `frontend` style it together with the native widgets.
"""

from html import escape
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
STYLESHEETS = ("base", "sidebar", "tables", "queue", "alert", "reports", "forms")  # In `frontend`, in this order

# The roles of the colors. `.streamlit/config.toml` repeats the main ones for the native widgets.
# Orange only ever means risk, and every text color has a contrast of at least 4.5:1 (WCAG AA). The
# days that can't be chosen in the calendar are paler on purpose.
LIGHT = {
    "canvas": "#f7f8f8",
    "surface": "#ffffff",
    "sunken": "#f5f6f6",
    "ink": "#12262b",
    "ink2": "#465b60",
    "ink3": "#566a6f",
    "line": "#dfe2e3",
    "line2": "#869094",
    "brand": "#0c5b62",
    "brand-wash": "#e0eeec",
    "on-brand": "#ffffff",
    "risk": "#eb6834",
    "risk-ink": "#a33f12",
    "risk-wash": "#fdf0ea",
    "calm": "#2a78d6",
    "side": "#0f2b31",
    "side2": "#1c3d44",
    "side-ink": "#c3d3d3",
    "side-quiet": "#8fa8aa",
    "shadow": "0 1px 2px rgb(15 43 49 / .06), 0 1px 1px rgb(15 43 49 / .04)",
    "float": "0 12px 32px rgb(15 43 49 / .16), 0 2px 6px rgb(15 43 49 / .08)",
}

DARK = {
    "canvas": "#0b1416",
    "surface": "#132023",
    "sunken": "#0f1a1d",
    "ink": "#e6eeed",
    "ink2": "#adbdbd",
    "ink3": "#8b9fa1",
    "line": "#25363a",
    "line2": "#5f7579",
    "brand": "#64c5c1",
    "brand-wash": "#15363a",
    "on-brand": "#0b1416",
    "risk": "#eb6834",
    "risk-ink": "#f79a70",
    "risk-wash": "#38211a",
    "calm": "#5b9ded",
    "side": "#081012",
    "side2": "#16282c",
    "side-ink": "#b9c9c9",
    "side-quiet": "#80989a",
    "shadow": "none",
    "float": "0 16px 40px rgb(0 0 0 / .5)",
}

_view = st.components.v2.component(
    "headwater_view", js=(HERE / "frontend" / "view.js").read_text(), isolate_styles=False
)

# ------------------------------------------------------------------------------------- Drawing


def style() -> None:
    """Add the stylesheet, with the colors of both themes.

    `view.js` names the theme that the browser shows, so a switch needs no new run of the app. The
    first colors are those of the last run, until the script has loaded.
    """
    first = DARK if st.context.theme.type == "dark" else LIGHT
    themes = {":root": first, ':root[data-theme="light"]': LIGHT, ':root[data-theme="dark"]': DARK}

    colors = "".join(
        f"{selector}{{{''.join(f'--{role}:{value};' for role, value in theme.items())}}}"
        for selector, theme in themes.items()
    )

    rules = "".join((HERE / "frontend" / f"{name}.css").read_text() for name in STYLESHEETS)
    st.html(f"<style>{colors}{rules}</style>")


def view(html: str, key: str, on_action=None) -> None:
    """Draw HTML. A click on an element with `data-act` calls `on_action(act, arg)` before the next run."""

    def act() -> None:
        action = st.session_state[key].get("action")
        if action and on_action:
            on_action(action["act"], action["arg"])

    _view(data=html, key=key, on_action_change=act)


def page_header(title: str, subtitle: str = ""):
    """Show the page's title on the left, and return the container for its controls on the right."""
    with st.container(horizontal=True, vertical_alignment="center", key="page-header", gap="medium"):
        with st.container(key="page-title"):
            note = f"<p>{escape(subtitle)}</p>" if subtitle else ""
            st.html(f'<div class="title"><h1>{escape(title)}</h1>{note}</div>')

        return st.container(horizontal=True, vertical_alignment="center", width="content", key="page-tools")


# ---------------------------------------------------------------------------------------- Pieces


def icon(name: str) -> str:
    return f'<span class="ms" aria-hidden="true">{name}</span>'


def account_id(bank: str, account: str) -> str:
    """An account as the bank writes it, in the font that keeps 0/D and 8/B apart."""
    return f'<span class="id">{escape(bank)}/{escape(account)}</span>'


def pair(payment) -> str:
    """The sender and the receiver of a payment, which can be a row of any table of payments."""
    sender = account_id(payment.from_bank, payment.from_account)
    receiver = account_id(payment.to_bank, payment.to_account)
    return f"{sender}{icon('arrow_right_alt')}{receiver}"


def band(score: float) -> str:
    """Sort a score into three bands that an analyst can act on."""
    return "High" if score >= 0.5 else "Medium" if score >= 0.2 else "Low"


def signal(score: float) -> str:
    """Draw one to three bars for the risk, so that it can be read without its color."""
    name = band(score)
    level = {"Low": 1, "Medium": 2, "High": 3}[name]
    return f'<span class="signal l{level}" role="img" aria-label="{name} risk"><i></i><i></i><i></i></span>'


def figures(values: dict[str, str], notes: dict[str, str] | None = None) -> str:
    """List labelled numbers, with a quiet note under those that have one."""
    items = []
    for label, value in values.items():
        note = f'<dd class="quiet">{notes[label]}</dd>' if notes else ""
        items.append(f"<div><dt>{label}</dt><dd>{value}</dd>{note}</div>")

    return f'<dl class="figures">{"".join(items)}</dl>'


def empty(symbol: str, title: str, text: str) -> str:
    """Say why there is nothing to show, and what to do about it."""
    return f'<div class="empty">{icon(symbol)}<h2>{escape(title)}</h2><p>{escape(text)}</p></div>'
