"""Tests of the dashboard's pages. Most of them run the app on the real scores, without a browser."""

import io
import re
import tomllib

import pandas as pd

import httpx2
from streamlit.testing.v1 import AppTest

import pytest

from aml.config import PROJ_ROOT
from aml.dashboard import api, data, store, ui, wording
from aml.dashboard.views import (
    account,
    alerts,
    capacity,
    check,
    controls,
    coverage,
    decisions,
    detail,
    money_map,
    queue,
)

APP = str(PROJ_ROOT / "aml" / "dashboard" / "app.py")
needs_scores = pytest.mark.skipif(bool(data.missing_files()), reason="Run notebooks 3.0 to 5.0 first")


@pytest.fixture(autouse=True)
def no_decisions():
    """Start every test without decisions, since all sessions share them."""
    store.decisions().clear()
    store.history().clear()


def open_page(name, params=None, **state):
    """Open the app on one of its pages, with some values already in the session."""
    app = AppTest.from_file(APP, default_timeout=120)
    app.session_state["jump"] = (name, params or {})

    for key, value in state.items():
        app.session_state[key] = value

    return app.run()


@pytest.fixture
def app():
    """The app as it opens: the first desk's queue of the latest day."""
    return AppTest.from_file(APP, default_timeout=120).run()


def desk_ids(desk=1, day=10):
    return queue.desk_queue(day, desk).index.tolist()


def keys(app):
    return [button.key for button in app.button]


def press(app, label):
    """Click the first button with a label, for the buttons without a key."""
    next(button for button in app.button if button.label == label).click().run()


def texts(app):
    """Everything that a page wrote with `st.html`."""
    return " ".join(html.value for html in app.get("html"))


# -------------------------------------------------------------------------------------- My queue


@needs_scores
def test_app_opens_on_the_riskiest_alert_of_the_desk(app):
    assert not app.exception
    assert app.session_state["queue_day"] == (10,)  # The latest day
    assert app.session_state["open_alert"] == desk_ids()[0]
    assert "True outcomes are shown" not in texts(app)  # Hidden by default


@needs_scores
@pytest.mark.parametrize(
    ("link", "place"),
    [({"day": "9", "desk": "7"}, (9, 7)), ({"day": "8", "desk": "41"}, (10, 1)), ({"desk": "²"}, (10, 1))],
)
def test_a_link_opens_its_day_and_desk(link, place):
    page = AppTest.from_file(APP, default_timeout=120)
    for name, value in link.items():
        page.query_params[name] = value

    page.run()

    assert not page.exception
    assert (*page.session_state["queue_day"], page.session_state["desk"]) == place


@needs_scores
def test_the_share_of_safer_alerts_rises_with_the_risk():
    today = store.alerts().query("day == 10")

    assert today["riskier_than"].iloc[0] > 0.99
    assert today["riskier_than"].iloc[-1] == 0


@needs_scores
def test_desks_share_the_days_as_the_capacity_page_says():
    table = store.alerts()
    load = table.groupby(["day", "desk"]).size()

    assert load[9, 0] == 147  # What Sep 9 has over the team's capacity
    assert (load[9].drop(0) == data.ALERTS_PER_DESK).all()
    assert load[10].sum() == 975 and load[10].max() <= data.ALERTS_PER_DESK

    groups = table[table["desk"] > 0].groupby(["day", "group"])["desk"].nunique()
    assert (groups == 1).all()


@needs_scores
def test_steps_move_through_the_queue(app):
    ids = desk_ids()
    assert app.button(key="hot-k-step").disabled

    app.button(key="hot-j-step").click().run()
    assert app.session_state["open_alert"] == ids[1]

    app.button(key="hot-k-step").click().run()
    assert app.session_state["open_alert"] == ids[0]


@needs_scores
def test_a_reason_records_the_decision_and_opens_the_next_alert(app):
    first, second, *_ = desk_ids()
    app.text_area(key=f"note-dismiss-{first}").set_value("Pays its supplier ")

    app.button(key=f"hot-1-dismiss-{first}").click().run()

    assert not app.exception
    decision = store.decisions()[first]
    assert (decision.verdict, decision.reason, decision.note) == (
        "dismissed",
        store.DISMISS_REASONS[0],
        "Pays its supplier",
    )
    assert app.session_state["open_alert"] == second

    app.button(key="hot-z-undo").click().run()
    assert store.decisions() == {}
    assert app.session_state["open_alert"] == first


@needs_scores
def test_the_confirmation_of_a_decision_goes_away(app):
    first = desk_ids()[0]
    app.button(key=f"hot-l-later-{first}").click().run()
    alert = store.alerts().loc[first]
    assert f"{wording.usd(alert['amount_in_usd'])} to {alert['to_account']} put aside for later" in texts(app)

    store.decisions()[first].at -= queue.TOAST
    app.run()

    assert "hot-z-undo" not in keys(app)


@needs_scores
def test_undo_brings_back_what_the_decision_replaced(app):
    first = desk_ids()[0]
    app.button(key=f"hot-l-later-{first}").click().run()
    app.button(key="hot-k-step").click().run()
    app.button(key=f"hot-1-escalate-{first}").click().run()
    assert store.verdict(first) == "escalated"

    app.button(key="hot-z-undo").click().run()

    assert store.verdict(first) == "later"


@needs_scores
def test_undo_leaves_the_decision_of_a_colleague_alone(app):
    first = desk_ids()[0]
    app.button(key=f"hot-1-dismiss-{first}").click().run()
    colleague = store.Decision("escalated", "Part of a linked pattern")
    store.decisions()[first] = colleague

    app.button(key="hot-z-undo").click().run()  # It was still on the screen

    assert store.decisions()[first] is colleague

    app.run()
    assert "hot-z-undo" not in keys(app)


def test_a_second_undo_does_nothing():
    def script():
        from aml.dashboard import store
        from aml.dashboard.views import queue

        store.decide([1], "dismissed", "Known counterparty")
        queue._undo()
        queue._undo()

    page = AppTest.from_function(script).run()

    assert not page.exception
    assert page.session_state["open_alert"] == 1
    assert store.decisions() == {}


@needs_scores
def test_a_double_click_finishes_what_it_interrupted():
    """The second click can stop the first one after the decision, but before the next alert opens."""

    def script():
        from aml.dashboard import store
        from aml.dashboard.views import controls, queue

        ids = queue.desk_queue(10, 1).index
        alert = store.alerts().loc[ids[0]]
        controls._decide(alert, "dismissed", "Known counterparty", lambda _: None)  # Stopped here
        controls._decide(alert, "dismissed", "Known counterparty", queue.go_on)

    page = AppTest.from_function(script, default_timeout=60)
    page.session_state["desk"], page.session_state["queue_day"] = 1, (10,)
    page.run()

    first, second, *_ = desk_ids()
    assert not page.exception
    assert page.session_state["open_alert"] == second
    assert [(i, step.verdict) for i, step in store.history()] == [(first, "dismissed")]
    assert not page.toast


@needs_scores
def test_a_decided_alert_can_be_reopened(app):
    first = desk_ids()[0]
    app.button(key=f"hot-1-dismiss-{first}").click().run()
    app.button(key="hot-k-step").click().run()

    app.button(key="hot-u-reopen").click().run()

    assert store.verdict(first) == "open"
    assert f"hot-1-dismiss-{first}" in keys(app)


@needs_scores
def test_a_changed_decision_keeps_its_history(app):
    first = desk_ids()[0]
    app.button(key=f"hot-1-dismiss-{first}").click().run()
    app.button(key="hot-k-step").click().run()
    app.button(key="hot-u-reopen").click().run()
    app.button(key=f"hot-1-escalate-{first}").click().run()

    steps = [(alert_id, step.verdict, step.by) for alert_id, step in store.history()]

    assert steps == [(first, "dismissed", 1), (first, "reopened", 1), (first, "escalated", 1)]

    [now] = decisions.decision_log(list(store.decisions().items())).itertuples()
    assert "Changed, was dismissed at" in decisions._changed(now)


@needs_scores
def test_a_decision_names_the_desk_that_made_it():
    alert = store.alerts().query("day == 10 and desk == 23").iloc[0]
    alert_id = int(alert["transaction_id"])
    page = open_page("alert", {"id": str(alert_id)}, desk=5, queue_day=(10,))
    assert "Desk 23 has this alert" in texts(page)

    page.button(key=f"hot-1-dismiss-{alert_id}").click().run()

    log = decisions.decision_log(list(store.decisions().items()))
    [row] = log.to_dict("records")
    assert (row["decided_by_desk"], row["queue_of_desk"]) == (5, 23)
    assert [len(decisions._of_desk(log, desk)) for desk in (5, 23, 7)] == [1, 1, 0]  # Both desks see it


@needs_scores
def test_a_click_after_a_colleague_changes_nothing_and_says_why(app):
    first = desk_ids()[0]
    colleague = store.decisions()[first] = store.Decision("escalated", "Part of a linked pattern")

    app.button(key=f"hot-1-dismiss-{first}").click().run()

    assert store.decisions()[first] is colleague
    assert [toast.value for toast in app.toast] == ["A colleague has already escalated this alert."]


@needs_scores
def test_a_decision_can_cover_the_whole_group(app):
    first = desk_ids()[0]
    mine = queue.desk_queue(10, 1)
    group = mine.index[mine["group"] == mine.loc[first, "group"]].tolist()
    assert len(group) > 1

    app.checkbox(key=f"group-escalate-{first}").check()
    app.button(key=f"hot-1-escalate-{first}").click().run()

    assert sorted(store.decisions()) == sorted(group)
    assert app.session_state["open_alert"] not in group


@needs_scores
def test_an_alert_put_aside_comes_back_at_the_end(app):
    ids = desk_ids()
    app.button(key=f"hot-l-later-{ids[0]}").click().run()
    assert app.session_state["open_alert"] == ids[1]

    store.decide(ids[1:], "dismissed", "Known counterparty")

    assert queue.next_waiting(queue.desk_queue(10, 1), ids[-1]) == ids[0]


@needs_scores
def test_a_finished_queue_says_so():
    store.decide(desk_ids(), "dismissed", "Known counterparty")

    page = open_page("queue")

    assert not page.exception
    assert "Your queue is clear" in texts(page)


def test_the_calendar_offers_only_the_days_with_alerts():
    counts = pd.Series({9: 1147, 10: 975})

    def choices(chosen):
        cells = [controls._day_cell(day, chosen, counts) for day in range(1, 31)]
        return re.findall(r'data-arg="(\d+)" aria-pressed="(\w+)"', "".join(cells))

    assert choices((10,)) == [("9", "false"), ("10", "true")]


# -------------------------------------------------------------------------------- The other pages


@pytest.fixture
def scoring_api(monkeypatch):
    """A scoring API that flags only ACH, and whose second account is new."""
    counts = {"sender_sent": 3, "sender_received": 1, "receiver_sent": 0, "receiver_received": 0}
    contributions = [{"feature": name, "value": value, "contribution": 0.1} for name, value in counts.items()]

    def explain(payment):
        score = 0.9 if payment["payment_format"] == "ACH" else 0.01
        return {"score": score, "alert": score >= 0.06, "threshold": 0.06, "contributions": contributions}

    health = {"status": "ok", "threshold": 0.06, "accounts": 4, "clock": "2022-09-08T23:59:00"}
    monkeypatch.setattr(api, "health", lambda: health)
    monkeypatch.setattr(api, "explain", explain)


@needs_scores
@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("alerts", "All alerts"),
        ("decisions", "Decisions"),
        ("check", "Payment check"),
        ("capacity", "Capacity"),
        ("coverage", "Coverage"),
        ("api", "Scoring API"),
    ],
)
def test_every_page_opens(name, title, scoring_api):
    store.decide(desk_ids()[:2], "escalated", "Part of a linked pattern")

    page = open_page(name)

    assert not page.exception
    assert f"<h1>{title}</h1>" in texts(page)


@needs_scores
def test_each_session_has_its_own_pages(app):
    other = AppTest.from_file(APP, default_timeout=120).run()

    assert app.session_state["pages"]["queue"] is not other.session_state["pages"]["queue"]


def test_the_app_names_the_files_that_it_misses(monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(data, "missing_files", lambda: [PROJ_ROOT / "models" / "model.json"])
    monkeypatch.setattr(ui, "view", lambda html, *args: shown.append(html))

    page = AppTest.from_file(APP, default_timeout=60).run()

    assert not page.exception
    assert "Still missing: models/model.json" in shown[0]


@needs_scores
def test_the_single_keys_can_be_turned_off(monkeypatch):
    shown, draw = [], ui.view
    monkeypatch.setattr(ui, "view", lambda html, *args: shown.append(html) or draw(html, *args))

    open_page("capacity")
    assert any('data-shortcuts="on"' in html for html in shown)
    shown.clear()

    open_page("capacity", shortcuts=False)
    assert any('data-shortcuts="off"' in html and "headwater_shortcuts=off" in html for html in shown)


@needs_scores
def test_an_alert_has_its_own_page_with_a_way_back():
    alert_id = int(store.alerts().index[-1])

    page = open_page("alert", {"id": str(alert_id)}, came_from="decisions")

    assert not page.exception
    assert f"hot-1-dismiss-{alert_id}" in keys(page)
    assert [link.label for link in page.get("page_link") if link.label.startswith("Back")] == ["Back to decisions"]


@needs_scores
@pytest.mark.parametrize("wanted", ["1", "x", "²", ""])
def test_an_unknown_alert_says_so(wanted):
    page = open_page("alert", {"id": wanted})

    assert not page.exception
    assert "<h1>Alert</h1>" in texts(page)


# --------------------------------------------------------------------------------- The open alert


def made_up_alert(tid=1, sender=1, receiver=2, time="2022-09-09 12:00", **fields):
    """An alert of $5,000 between two accounts, named after their numbers."""
    return pd.Series({
        "transaction_id": tid,
        "timestamp": pd.Timestamp(time),
        "sender": sender,
        "from_bank": f"{sender:03d}",
        "from_account": f"80000{sender}",
        "receiver": receiver,
        "to_bank": f"{receiver:03d}",
        "to_account": f"80000{receiver}",
        "amount_paid": 5000.0,
        "payment_currency": "US Dollar",
        "amount_received": 5000.0,
        "receiving_currency": "US Dollar",
        "amount_in_usd": 5000.0,
        "score": 0.9,
        "is_laundering": False,
        "typology": None,
        **fields,
    })


@pytest.mark.parametrize(
    ("sender", "receiver", "relation", "account"),
    [
        (1, 2, "Same two accounts", ""),
        (2, 1, "The receiver paid the sender", ""),
        (1, 3, "The sender also paid", "003/800003"),
        (3, 2, "The receiver was also paid by", "003/800003"),
        (3, 1, "The sender was paid by", "003/800003"),
        (2, 3, "The receiver paid", "003/800003"),
        (1, 1, "The sender paid itself", ""),
        (2, 2, "The receiver paid itself", ""),
    ],
)
def test_a_linked_alert_says_how_it_is_related(sender, receiver, relation, account):
    alert, other = made_up_alert(), made_up_alert(2, sender, receiver)

    assert detail._relation(alert, other) == relation
    assert account in detail._other_side(alert, other)
    assert bool(detail._other_side(alert, other)) is bool(account)


@pytest.mark.parametrize(
    ("time", "text"),
    [
        ("2022-09-09 23:00", "No money out in<br>the 24 hours after"),
        ("2022-09-10 01:00", "No money out by<br>the end of Sep 10"),  # The data ends before 24 hours have passed
    ],
)
def test_the_money_map_claims_no_more_than_the_data_shows(time, text):
    nobody = {"accounts": [], "rest": {"accounts": 0, "usd": 0.0, "alerts": 0}}
    sides = dict.fromkeys(("payers", "payees", "other_payers", "other_payees"), nobody)
    left_out = {
        "between": {"payments": 2, "usd": 272_625.0},
        "sent": {"payments": 0, "usd": 0.0},
        "received": {"payments": 1, "usd": 17_572.0},
    }

    drawing = money_map.draw(made_up_alert(time=time), {**sides, "repeats": 0, "left_out": left_out})

    assert text in drawing
    between, received = "2 more payments from the sender to the receiver", "1 other payment to the receiver"
    assert f"Not drawn, within 24 hours: {between} ($272,625) and {received} ($17,572)." in drawing


def test_an_exact_amount_is_shown_where_the_headline_shortens_or_converts_it():
    million = {"amount_paid": 30_574_192.4, "amount_received": 30_574_192.4, "amount_in_usd": 30_574_192.4}
    euros = {"amount_paid": 10.0, "payment_currency": "Euro", "amount_received": 10.0, "receiving_currency": "Euro"}

    assert detail._exact(made_up_alert()) == ""
    assert detail._exact(made_up_alert(**million)) == " (30,574,192.40 US Dollar)"
    assert detail._exact(made_up_alert(**euros)) == " (10.00 Euro)"
    assert detail._exact(made_up_alert(amount_received=9.0)) == " (5,000.00 US Dollar received as 9.00 US Dollar)"


@needs_scores
def test_every_kind_of_fact_has_an_icon_and_a_question():
    kinds = {fact.kind for _, alert in store.alerts().head(60).iterrows() for fact in detail.load(alert)["facts"]}

    assert len(kinds) >= 5
    assert kinds <= set(detail.CHECKS)


def test_only_laundering_has_an_orange_outcome():
    assert "legitimate" in detail._outcome(made_up_alert())
    assert "legitimate" not in detail._outcome(made_up_alert(is_laundering=True, typology="Fan-out"))


# --------------------------------------------------------------------------------------- Accounts


@needs_scores
def test_an_account_lists_its_alerts_whatever_was_filtered_before():
    alert = store.alerts().iloc[1]  # Its sender has several alerts
    page = open_page("queue", trail=[int(alert["sender"])], risk=["Low"], state="escalated", extra="unassigned")
    assert not page.exception

    [button] = [button for button in page.button if (button.label or "").startswith("List its")]
    button.click().run()

    assert not page.exception
    assert page.session_state["search"] == f"{alert['from_bank']}/{alert['from_account']}"
    assert page.session_state["list_days"] == data.TEST_DAYS
    assert [page.session_state[key] for key in ("risk", "state", "extra")] == [[], None, None]


@needs_scores
def test_an_account_names_its_transfers_to_itself():
    sender = int(store.alerts().iloc[0]["sender"])
    history = store.account_history(sender)
    itself = (history["counterparty"] == sender).sum()

    profile = account.profile(sender, history)

    assert f"<dt>Payments</dt><dd>{len(history):,}</dd>" in profile
    assert ("The sums leave out" in profile) == (itself > 0)


# -------------------------------------------------------------------------- All alerts and decisions


@needs_scores
def test_find_takes_an_account_a_bank_or_an_alert_number():
    table = store.alerts()
    alert = table.iloc[0]
    account = f"{alert['from_bank']} / {alert['from_account']}"

    by_account = alerts.find(table, account.lower(), [], None, None)
    by_number = alerts.find(table, str(alert["transaction_id"]), [], None, None)

    involved = table["sender"].eq(alert["sender"]) | table["receiver"].eq(alert["sender"])
    assert len(by_account) == involved.sum()
    assert by_number.index.tolist() == [alert["transaction_id"]]


@needs_scores
def test_find_filters_by_risk_decision_and_desk():
    table = store.alerts()
    store.decide([int(table.index[0])], "escalated", "Part of a linked pattern")

    assert alerts.find(table, "", ["High"], None, None)["score"].min() >= 0.5
    assert alerts.find(table, "", [], "escalated", None).index.tolist() == [table.index[0]]
    assert len(alerts.find(table, "", [], None, "unassigned")) == 147


@needs_scores
def test_the_decision_log_exports_what_an_auditor_needs():
    alert_id = desk_ids()[0]
    store.decide([alert_id], "escalated", "Unusual amount for the sender", "Ask the branch")

    [row] = decisions.decision_log(list(store.decisions().items())).to_dict("records")

    assert (row["alert"], row["decision"], row["queue_of_desk"]) == (alert_id, "escalated", 1)
    assert (row["reason"], row["note"]) == ("Unusual amount for the sender", "Ask the branch")


@needs_scores
def test_the_detail_shows_outcomes_only_on_request(monkeypatch):
    alert = store.alerts().iloc[0]

    assert "True outcome" not in detail.html(alert, detail.load(alert))  # Hidden by default

    monkeypatch.setattr(store, "show_outcomes", lambda: True)
    assert "True outcome: laundering, Fan-out" in detail.html(alert, detail.load(alert))


@pytest.mark.parametrize("module", ["alerts", "decisions"])
def test_a_row_of_a_list_opens_its_alert(module):
    def script(module):
        import importlib

        importlib.import_module(f"aml.dashboard.views.{module}").on_action("alert", "7")

    page = AppTest.from_function(script, args=(module,)).run()

    assert page.session_state["jump"] == ("alert", {"id": "7"})
    assert page.session_state["came_from"] == module


@needs_scores
def test_the_calendar_changes_the_day():
    def script():
        from unittest.mock import patch

        from aml.dashboard import ui
        from aml.dashboard.views import controls

        with patch.object(ui, "view") as view:
            controls.day_picker("list_days", both=True)

        choose = view.call_args.args[2]
        choose("day", "9-10")

    page = AppTest.from_function(script, default_timeout=60).run()

    assert not page.exception
    assert page.session_state["list_days"] == (9, 10)


@needs_scores
def test_the_second_page_continues_where_the_first_one_ends(monkeypatch):
    shown = []
    draw = alerts.alert_table
    monkeypatch.setattr(alerts, "alert_table", lambda rows, *args: shown.append(rows) or draw(rows, *args))

    open_page("alerts")
    open_page("alerts", list_page=2)

    table = store.alerts().query("day == 10")
    assert shown[0].index.tolist() == table.index[: alerts.ROWS].tolist()
    assert shown[-1].index.tolist() == table.index[alerts.ROWS : 2 * alerts.ROWS].tolist()


@needs_scores
def test_a_search_says_that_the_other_day_has_the_alert():
    friday = int(store.alerts().query("day == 9").index[0])
    page = open_page("alerts", search=str(friday))

    press(page, "Show both days")

    assert not page.exception
    assert page.session_state["list_days"] == data.TEST_DAYS
    assert "Show both days" not in [button.label for button in page.button]


@needs_scores
def test_an_exported_note_can_not_run_as_a_formula():
    waiting = int(store.alerts().query("desk == 0").index[0])
    store.decide([waiting], "escalated", "Part of a linked pattern", "=1+1")

    log = decisions.decision_log(list(store.decisions().items()))
    [row] = pd.read_csv(io.StringIO(decisions.export(log))).to_dict("records")

    assert row["note"] == "'=1+1"
    assert pd.isna(row["queue_of_desk"])  # It waits without a desk


@needs_scores
def test_a_note_is_shown_as_text():
    first = desk_ids()[0]
    store.decide([first], "escalated", "Part of a linked pattern", "<b>Ask</b>")

    assert "&lt;b&gt;Ask&lt;/b&gt;" in decisions.decision_table(decisions.decision_log(list(store.history())))
    assert "&lt;b&gt;Ask&lt;/b&gt;" in controls._decision_text(store.decisions()[first])


# -------------------------------------------------------------------------- Capacity and coverage


@needs_scores
def test_capacity_compares_another_team_with_today():
    budget = store.card()["alert_budget"]
    curve = capacity.team_curve(20, 25)
    today, smaller = (curve[curve["budget"] == size].iloc[0] for size in (budget, 500))

    assert today["recall"] == pytest.approx(store.card()["test_results"]["recall"])
    assert "This is today's team." in capacity.outcome((40, 25), today, today)
    assert "fewer than today" in capacity.outcome((20, 25), smaller, today)

    same = capacity.outcome((20, 50), today, today)  # Half the analysts, and twice the alerts for each
    assert "same capacity as today's 40 analysts" in same and "This is today's team" not in same
    assert "about 10 minutes instead of 20" in same


@pytest.mark.parametrize(
    ("share", "text"), [(0.42, "about 4 in 10"), (0.26, "about 1 in 4"), (0.14, "about 1 in 7"), (0, "none")]
)
def test_a_ratio_stays_close_to_its_share(share, text):
    assert capacity._ratio(share) == text


@needs_scores
def test_capacity_marks_today_only_among_teams_with_the_same_workload():
    budget = store.card()["alert_budget"]

    def chart(each):
        curve = capacity.team_curve(40, each)
        chosen, today = (curve[curve["budget"] == size].iloc[0] for size in (40 * each, budget))
        return capacity.catch_curve(curve, each, chosen, today)

    assert "<span>Today <b>" in chart(25)
    assert "<span>Today's capacity <b>" in chart(50)


@needs_scores
def test_capacity_mentions_an_overrun_only_if_there_is_one():
    curve = capacity.team_curve(20, 25)
    today, smaller = (curve[curve["budget"] == size].iloc[0] for size in (1000, 500))

    assert "doesn't remove the overrun" in capacity.outcome((40, 25), today, today)
    assert max(smaller["daily_alerts"]) <= 500
    assert "overrun" not in capacity.outcome((20, 25), smaller, today)


@pytest.mark.parametrize(
    ("alerts_by_day", "title", "text"),
    [
        ((1147, 975), "Friday went 147 alerts over", "6 analysts. Saturday fit, with 25 to spare."),
        ((900, 975), "The team can review every alert", "Both days fit"),
        ((1147, 1010), "Both days went over", "Friday by 147 and Saturday by 10."),
    ],
)
def test_capacity_says_which_days_fit(alerts_by_day, title, text):
    verdict = capacity._verdict(pd.Series(alerts_by_day, index=data.TEST_DAYS), 1000)

    assert title in verdict[0]
    assert text in verdict[1]


@needs_scores
def test_coverage_names_what_is_missed():
    table = store.schemes(store.card()["threshold"]).replace({"typology": {"Untyped": coverage.UNKNOWN}})

    assert "337 of 398 payments" in coverage.summary(table)
    assert set(table["typology"]) == set(coverage.SCHEMES)


@pytest.mark.parametrize(
    ("path", "accounts"), [("M6 16 34 5M6 16H34M6 16 34 27", 4), ("M8 5H36M8 16H36M8 27H36", 6), ("M14 20 30 12", 2)]
)
def test_glyphs_draw_one_dot_for_each_account(path, accounts):
    assert coverage.glyph(path).count("<circle") == accounts


# ---------------------------------------------------------------------------------- Payment check


def test_the_check_explains_when_the_api_is_down(monkeypatch):
    def script():
        from aml.dashboard.views import check

        check.page()

    monkeypatch.setattr(api, "URL", "http://127.0.0.1:9")  # Nothing listens there
    api.health.clear()
    page = AppTest.from_function(script, default_timeout=60).run()
    api.health.clear()

    assert not page.exception
    assert [button.label for button in page.button] == ["Try again"]


CLOCK = pd.Timestamp("2022-09-08 23:59").to_pydatetime()


def result(score):
    contributions = [{"feature": "hour", "value": 7, "contribution": 0.5}]
    return {"score": score, "alert": score >= 0.06, "threshold": 0.06, "contributions": contributions}


def test_the_answer_says_whether_the_payment_raises_an_alert():
    assert "Yes, it would raise an alert" in check.answer(result(0.9), {"ACH": 0.9})
    assert "No, it would not raise an alert" in check.answer(result(0.01), {"ACH": 0.01})


@pytest.mark.parametrize(
    ("formats", "title"),
    [
        ({"ACH": 0.9, "Wire": 0.1}, "Every format would raise an alert"),
        ({"ACH": 0.01, "Wire": 0.02}, "No format would raise an alert"),
        ({"ACH": 0.9, "Wire": 0.01}, "Only ACH would raise an alert"),
        ({"ACH": 0.9, "Cash": 0.9, "Wire": 0.01}, "ACH and Cash would raise an alert"),
        ({"ACH": 0.9, "Wire": None}, "<h3>ACH would raise an alert"),  # Not "only", since one answer is missing
    ],
)
def test_the_answer_compares_the_formats(formats, title):
    answer = check.answer(result(0.9), formats)

    assert title in answer
    assert ("did not answer for Wire" in answer) is (formats["Wire"] is None)


def test_a_check_scores_the_payment_in_every_format(scoring_api):
    result, formats = check._check({**api.EXAMPLE, "timestamp": "2022-09-08T23:59:00"}, CLOCK)

    assert result["alert"]
    assert formats == {name: 0.9 if name == "ACH" else 0.01 for name in api.PAYMENT_FORMATS}


def test_a_check_before_the_time_of_the_service_is_refused(scoring_api):
    result, formats = check._check({**api.EXAMPLE, "timestamp": "2022-09-08T08:00:00"}, CLOCK)

    assert "already seen payments up to Sep 8 at 23:59" in result["error"]
    assert result["clock"] == CLOCK.isoformat()
    assert formats == {}


@needs_scores
def test_a_check_of_another_payment_lets_go_of_the_alert(scoring_api):
    alert_id = desk_ids()[0]
    page = open_page("check", open_alert=alert_id)
    assert f"Filled in from alert {alert_id}" in texts(page)
    assert not page.warning  # The ID is right, even if the account is new

    page.text_input(key="form_from_account").set_value("800737690").run()

    assert not page.exception
    assert f"alert {alert_id}" not in texts(page)
    assert "Check the ID" in page.warning[0].value


@needs_scores
def test_a_check_in_another_format_still_knows_the_accounts(scoring_api):
    alert_id = desk_ids()[0]
    page = open_page("check", open_alert=alert_id)
    assert page.session_state["checked"][0]["alert"]

    page.selectbox(key="form_payment_format").set_value("Wire").run()

    assert not page.session_state["checked"][0]["alert"]  # The answer follows the form at once
    assert f"Between the two accounts of alert {alert_id}" in texts(page)
    assert not page.warning


def test_a_check_from_an_alert_says_what_the_service_does_not_know():
    alert = made_up_alert(payment_format="ACH")
    same = {field: alert[field] for field in api.EXAMPLE}

    context = check._context(same, alert, ["002/800002"], CLOCK)

    assert context.startswith("Alert 1 scored 0.900.")
    assert "only up to Sep 8 at 23:59 and doesn't count the alert's own." in context
    assert "By then, 002/800002 had made and received none." in context
    assert "scored" not in check._context({**same, "payment_format": "Wire"}, alert, [], CLOCK)


def test_the_time_of_the_service_can_be_taken_over():
    def script():
        from aml.dashboard.views import check

        check._use_clock("2022-09-09T08:30:00")
        check._use_clock("2022-09-09T08:30:00")  # A double click

    page = AppTest.from_function(script)
    page.session_state["checked"] = ({}, {"error": "Too early"}, {})
    page.run()

    assert not page.exception
    assert page.session_state["form_timestamp"] == pd.Timestamp("2022-09-09 08:30")
    assert "checked" not in page.session_state


@needs_scores
def test_a_check_started_from_an_alert_forgets_the_previous_result():
    def script():
        from aml.dashboard import store
        from aml.dashboard.views import check

        check.start_from(int(store.alerts().index[0]))

    form = AppTest.from_function(script, default_timeout=60)
    form.session_state["checked"] = ({}, {"score": 0.5}, {})  # Another payment's result

    form.run()

    assert not form.exception
    assert "checked" not in form.session_state
    assert form.session_state["form_from_account"] == store.alerts().iloc[0]["from_account"]
    assert form.session_state["jump"] == ("check", {})


# -------------------------------------------------------------------------------- Scoring API


def test_explain_names_each_rejected_field_and_why(monkeypatch):
    reason = "Input should be less than or equal to 10000000000000"
    detail = [{"type": "less_than_equal", "loc": ["body", "amount_paid"], "msg": reason}]
    response = httpx2.Response(422, json={"detail": detail})
    monkeypatch.setattr(api.httpx2, "post", lambda *args, **kwargs: response)

    assert f"amount paid: {reason}" in api.explain({})["error"]


def test_explain_states_the_api_clock_after_a_time_order_conflict(monkeypatch):
    health = {"status": "ok", "threshold": 0.06, "accounts": 4, "clock": "2022-09-10T08:30:00"}
    conflict = httpx2.Response(409, json={"detail": "Out of time order"})

    def get_health(url, **kwargs):
        return httpx2.Response(200, json=health, request=httpx2.Request("GET", url))

    monkeypatch.setattr(api.httpx2, "post", lambda *args, **kwargs: conflict)
    monkeypatch.setattr(api.httpx2, "get", get_health)

    result = api.explain({})
    api.health.clear()  # Forget the fake health

    assert result["error"] == "The API has already seen Sep 10 at 08:30. Use that time or later."
    assert result["clock"] == health["clock"]


def test_explain_explains_a_dropped_connection(monkeypatch):
    def drop(*args, **kwargs):
        raise httpx2.RemoteProtocolError("Server disconnected without sending a response.")

    monkeypatch.setattr(api.httpx2, "post", drop)

    assert "stopped answering" in api.explain({})["error"]


def test_check_names_every_mistake_in_the_form():
    mistakes = {**api.EXAMPLE, "from_bank": "21x", "to_account": "", "amount_paid": 0.0}

    assert api.check(api.EXAMPLE) == []
    assert len(api.check(mistakes)) == 3


def test_unknown_accounts_names_an_account_without_history():
    counts = {"sender_sent": 0, "sender_received": 0, "receiver_sent": 2, "receiver_received": 0}
    contributions = [{"feature": name, "value": value} for name, value in counts.items()]

    assert api.unknown_accounts(api.EXAMPLE, contributions) == ["021174/800737690"]


@pytest.mark.parametrize("status", [200, 502])
def test_something_else_at_the_address_is_not_a_crash(monkeypatch, status):
    def answer(url, **kwargs):
        return httpx2.Response(status, text="<html>", request=httpx2.Request("GET", url))

    monkeypatch.setattr(api.httpx2, "get", answer)
    monkeypatch.setattr(api.httpx2, "post", answer)

    api.health.clear()
    assert api.health() is None
    assert "error" in api.explain({})
    api.health.clear()


# ------------------------------------------------------------------------------------------ Style


def test_native_widgets_share_the_main_colors():
    config = tomllib.loads((ui.HERE / ".streamlit" / "config.toml").read_text())["theme"]

    for name, colors in (("light", ui.LIGHT), ("dark", ui.DARK)):
        theme = config[name]
        assert (theme["primaryColor"], theme["textColor"]) == (colors["brand"], colors["ink"])
        assert (theme["backgroundColor"], theme["secondaryBackgroundColor"]) == (colors["surface"], colors["canvas"])


def test_the_stylesheets_use_only_colors_and_sizes_that_exist():
    rules = "".join((ui.HERE / "frontend" / f"{name}.css").read_text() for name in ui.STYLESHEETS)
    defined = set(ui.LIGHT) | set(re.findall(r"--([\w-]+):", rules)) | {"waiting", "limit", "axis"}  # Set in HTML

    assert set(ui.LIGHT) == set(ui.DARK)
    assert set(re.findall(r"var\(--([\w-]+)", rules)) <= defined
    assert {path.stem for path in (ui.HERE / "frontend").glob("*.css")} == set(ui.STYLESHEETS)
