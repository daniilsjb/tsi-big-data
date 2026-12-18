// Draws the HTML that Python sends, and reports clicks on elements with a data-act attribute.
// Elements with data-tip get a tooltip, and containers keyed "hot-<key>" react to that key.

let tip;

function showTip(target) {
  if (!tip) {
    tip = document.body.appendChild(document.createElement("div"));
    tip.className = "hw-tip";
    tip.setAttribute("role", "tooltip");
  }
  tip.textContent = target.dataset.tip;
  tip.classList.add("on");
  const box = target.getBoundingClientRect();
  const { offsetWidth: width, offsetHeight: height } = tip;
  const left = Math.min(Math.max(box.left + box.width / 2 - width / 2, 8), innerWidth - width - 8);
  const above = box.top - height - 8;
  tip.style.left = `${left}px`;
  tip.style.top = `${above > 8 ? above : box.bottom + 8}px`;
}

const hideTip = () => tip?.classList.remove("on");

function onHover(event) {
  const target = event.target.closest?.("[data-tip]");
  target ? showTip(target) : hideTip();
}

function onKey(event) {
  if (event.key === "Escape") onEscape(event);
  if (event.key === "Enter" && !event.shiftKey && event.target.closest?.('[class*="st-key-note-"]')) {
    event.preventDefault();
    event.target.blur(); // The note is finished, so the number keys choose a reason again
    return;
  }
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
  if (event.target.closest?.("input:not([type=checkbox]), textarea, select, [role=combobox], [role=slider]")) return;
  if (document.querySelector("[role=dialog][aria-modal=true]")) return;
  if (document.querySelector("[data-shortcuts=off]")) return;
  const key = event.key.toLowerCase();
  if (!/^[a-z0-9]$/.test(key) || !hotButton(key)) return;
  event.preventDefault();
  if (!running()) press(key);
  else if (key !== "l") hold(key); // "Later" would put aside an alert that nobody has seen yet
}

function onEscape(event) {
  hideTip();
  if (event.target.closest?.('[class*="st-key-note-"]')) event.target.blur(); // Saves a note before its menu closes
  // The drawer closes itself only while it has the focus, which gets lost when its content changes
  if (document.activeElement === document.body)
    document.querySelector('[role=dialog] button[aria-label="Close"]')?.click();
}

const running = () => document.querySelector("[data-testid=stApp]")?.dataset.testScriptState === "running";

function hotButton(key) {
  const buttons = [...document.querySelectorAll(`[class*="st-key-hot-${key}-"] button`)];
  return buttons.findLast((button) => !button.disabled && button.checkVisibility({ visibilityProperty: true }));
}

// A key that is pressed while the page still loads waits for the new buttons
let held;

function hold(key) {
  if (!held) requestAnimationFrame(release);
  held ??= key;
}

function release() {
  if (running()) return requestAnimationFrame(release);
  const key = held;
  held = undefined;
  press(key);
}

function press(key) {
  hotButton(key)?.click();
  if (key === "d" || key === "e") focusMenu(performance.now() + 1000);
}

// Moves the focus into the menu of reasons, so that Tab reaches the note and the group
function focusMenu(deadline) {
  const menu = document.querySelector('[class*="st-key-reasons-"]')?.closest('[data-testid="stPopoverBody"]');
  if (!menu) return performance.now() < deadline && requestAnimationFrame(() => focusMenu(deadline));
  menu.tabIndex = -1;
  menu.focus({ preventScroll: true });
}

// Streamlit applies a chosen theme at once, and the app's own colors follow it
function followTheme() {
  const app = document.querySelector("[data-testid=stApp]");
  const name = () => (document.documentElement.dataset.theme = getComputedStyle(app).colorScheme);
  new MutationObserver(name).observe(app, { attributes: true, attributeFilter: ["class"] });
  name();
}

if (!window.headwaterListens) {
  window.headwaterListens = true;
  followTheme();
  document.addEventListener("pointerover", onHover);
  document.addEventListener("focusin", onHover);
  document.addEventListener("focusout", hideTip);
  document.addEventListener("scroll", hideTip, true);
  document.addEventListener("keydown", onKey, true); // Before a menu handles the key itself
}

// In a narrow window the queue's list folds into one row, and a wide window always shows it
const narrow = matchMedia("(max-width: 1199px)");
const fold = (root) => root.querySelectorAll("details.fold").forEach((list) => (list.open = !narrow.matches));
narrow.addEventListener("change", () => fold(document));

export default function ({ data, parentElement, setTriggerValue }) {
  let root = parentElement.querySelector(":scope > .hw");
  if (!root) {
    root = parentElement.appendChild(document.createElement("div"));
    root.className = "hw";
  }
  if (root.source !== data) {
    const scrolled = root.querySelector("[data-scroll]")?.scrollTop ?? 0;
    const focused = root.contains(document.activeElement) ? document.activeElement.dataset : null;
    root.source = data;
    const before = root.querySelector("[data-alert]")?.dataset.alert;
    root.innerHTML = data;
    fold(root);
    const remembered = root.querySelector("[data-remember]")?.dataset.remember; // A cookie, e.g., headwater_desk=5
    if (remembered) document.cookie = `${remembered}; path=/; max-age=31536000; samesite=lax`;
    const opened = root.querySelector("[data-alert]")?.dataset.alert;
    if (before && before !== opened) root.closest("[data-testid=stMain]")?.scrollTo(0, 0); // Start the next alert at its top
    hideTip();
    const scroller = root.querySelector("[data-scroll]");
    if (scroller) {
      scroller.scrollTop = scrolled;
      const current = scroller.querySelector("[aria-current=true]");
      if (current) {
        const top = current.offsetTop - scroller.offsetTop;
        const bottom = top + current.offsetHeight;
        if (top < scroller.scrollTop + 40) scroller.scrollTop = top - 40;
        else if (bottom > scroller.scrollTop + scroller.clientHeight)
          scroller.scrollTop = bottom - scroller.clientHeight + 40;
      }
    }
    if (focused?.act) {
      root.querySelector(`[data-act="${focused.act}"][data-arg="${focused.arg}"]`)?.focus({ preventScroll: true });
    }
  }
  document.querySelector('[class*="st-key-menu-"][class*="-here"] a')?.setAttribute("aria-current", "page");
  document.querySelector("[data-testid=stMainMenuButton]")?.setAttribute("aria-label", "Theme");
  root.onclick = (event) => {
    const target = event.target.closest("[data-act]");
    if (!target) return;
    event.preventDefault();
    target.classList.add("pending");
    setTriggerValue("action", { act: target.dataset.act, arg: target.dataset.arg ?? "" });
  };
}
