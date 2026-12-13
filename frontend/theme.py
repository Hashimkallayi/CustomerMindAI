"""Premium light, dark and system theme styles for the Streamlit shell."""

_LIGHT_CSS = """
:root {
  color-scheme: light;
  --cm-bg: #f5f7fb;
  --cm-surface: #ffffff;
  --cm-surface-muted: #f8fafc;
  --cm-border: #e5eaf2;
  --cm-text: #17243b;
  --cm-muted: #64748b;
  --cm-accent: #087eaf;
  --cm-accent-soft: #e5f6fc;
  --cm-success: #16835d;
  --cm-warning: #b7791f;
  --cm-danger: #c2414b;
}
"""

_DARK_CSS = """
:root {
  color-scheme: dark;
  --cm-bg: #101722;
  --cm-surface: #172231;
  --cm-surface-muted: #1d2b3c;
  --cm-border: #2a394b;
  --cm-text: #e8eef6;
  --cm-muted: #9cacc0;
  --cm-accent: #45bddc;
  --cm-accent-soft: #193748;
  --cm-success: #52c69b;
  --cm-warning: #e8b65f;
  --cm-danger: #f17d86;
}
"""

_BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="st-"], button, input, textarea, select {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.stApp {
  background: var(--cm-bg);
  color: var(--cm-text);
  transition: background-color 180ms ease, color 180ms ease;
}
[data-testid="stSidebar"] {
  background: var(--cm-surface);
  border-right: 1px solid var(--cm-border);
}
[data-testid="stMainBlockContainer"] {
  max-width: 1440px;
  padding-top: 2rem;
  padding-bottom: 4rem;
  animation: cm-enter 180ms ease-out;
}
[data-testid="stMetric"] {
  background: var(--cm-surface);
  border: 1px solid var(--cm-border);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  box-shadow: 0 2px 8px rgba(20, 42, 70, 0.035);
}
[data-testid="stMetricLabel"] { color: var(--cm-muted); }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--cm-border);
  border-radius: 12px;
  overflow: hidden;
}
div[data-testid="stForm"], div[data-testid="stExpander"] {
  border-color: var(--cm-border);
  border-radius: 12px;
}
button[kind="primary"] {
  background: var(--cm-accent);
  border-color: var(--cm-accent);
  transition: transform 120ms ease, filter 120ms ease;
}
button[kind="primary"]:hover { filter: brightness(1.05); transform: translateY(-1px); }
button[kind="primary"]:active { transform: translateY(0); }
.cm-eyebrow {
  color: var(--cm-accent);
  font-size: .76rem;
  font-weight: 700;
  letter-spacing: .12em;
  text-transform: uppercase;
  margin-bottom: .35rem;
}
.cm-subtitle { color: var(--cm-muted); margin-top: -.5rem; }
.cm-brand-mark {
  align-items: center;
  background: var(--cm-accent-soft);
  border: 1px solid var(--cm-border);
  border-radius: 10px;
  color: var(--cm-accent);
  display: inline-flex;
  font-size: .8rem;
  font-weight: 700;
  height: 34px;
  justify-content: center;
  letter-spacing: .04em;
  margin-right: .55rem;
  width: 34px;
}
.cm-card {
  background: var(--cm-surface);
  border: 1px solid var(--cm-border);
  border-radius: 14px;
  padding: 1rem 1.1rem;
}
@keyframes cm-enter {
  from { opacity: .8; transform: translateY(3px); }
  to { opacity: 1; transform: translateY(0); }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: .01ms !important;
    transition-duration: .01ms !important;
    scroll-behavior: auto !important;
  }
}
"""


def theme_css(mode: str) -> str:
    """Return CSS variables for system preference or a user-selected theme."""

    if mode == "Dark":
        variables = _DARK_CSS
    elif mode == "Light":
        variables = _LIGHT_CSS
    else:
        variables = f"""
{_LIGHT_CSS}
@media (prefers-color-scheme: dark) {{
  :root {{
    color-scheme: dark;
    --cm-bg: #101722;
    --cm-surface: #172231;
    --cm-surface-muted: #1d2b3c;
    --cm-border: #2a394b;
    --cm-text: #e8eef6;
    --cm-muted: #9cacc0;
    --cm-accent: #45bddc;
    --cm-accent-soft: #193748;
    --cm-success: #52c69b;
    --cm-warning: #e8b65f;
    --cm-danger: #f17d86;
  }}
}}
"""
    return f"<style>{variables}{_BASE_CSS}</style>"
