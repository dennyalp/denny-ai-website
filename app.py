"""Denny Alappattu | Data Science & Machine Learning

Initial Streamlit portfolio and LFMC dashboard shell.
Replace the illustrative LFMC data adapter with the production model pipeline later.
"""

from __future__ import annotations

from datetime import date, timedelta
from html import escape
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Site configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Denny Alappattu | Data Science & Machine Learning",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

SITE = {
    "name": "Denny Alappattu",
    "title": "Data Science & Machine Learning",
    "tagline": "Turning environmental and operational data into practical machine learning solutions.",
    "location": "Denver, Colorado",
    # Add real profile URLs when ready, e.g. "https://www.linkedin.com/in/..."
    "linkedin": "https://www.linkedin.com/in/denny-alappattu/",
    "github": "https://github.com/dennyalp",
    "email": "dennyalp@gmail.com",
}

NAV_ITEMS = {
    "Home": "⌂",
    "About Me": "◎",
    "ML Projects": "◇",
    "LFMC Dashboard": "◫",
    "Contact": "✉",
}

NAVY = "#0B1F3A"
BLUE = "#2563EB"
SKY = "#38BDF8"
INK = "#172033"
MUTED = "#64748B"
BORDER = "#DCE5F0"
SURFACE = "#F6F9FC"


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            --navy: {NAVY};
            --blue: {BLUE};
            --sky: {SKY};
            --ink: {INK};
            --muted: {MUTED};
            --border: {BORDER};
            --surface: {SURFACE};
        }}

        html, body, [class*="css"] {{
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
                         "Segoe UI", sans-serif;
            color: var(--ink);
        }}

        .stApp {{ background: #FFFFFF; }}
        [data-testid="stHeader"] {{ background: rgba(255,255,255,.86); }}
        [data-testid="stToolbar"] {{ right: 1rem; }}
        [data-testid="stDecoration"] {{ background: linear-gradient(90deg, var(--navy), var(--blue), var(--sky)); }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #071629 0%, #0B1F3A 58%, #0D2B4F 100%);
            border-right: 0;
        }}
        [data-testid="stSidebar"] * {{ color: #EAF2FB; }}
        [data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.12); }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label {{
            padding: .44rem .6rem;
            border-radius: .6rem;
            transition: all .2s ease;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
            background: rgba(255,255,255,.08);
        }}
        [data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {{
            border-color: #7DD3FC;
        }}

        .block-container {{
            max-width: 1180px;
            padding-top: 2.5rem;
            padding-bottom: 4rem;
        }}

        h1, h2, h3 {{ color: var(--navy); letter-spacing: -.025em; }}
        h1 {{ font-weight: 760; }}
        h2 {{ font-weight: 720; margin-top: 1.2rem; }}
        p {{ line-height: 1.7; }}

        .brand-mark {{
            width: 46px; height: 46px; border-radius: 14px;
            display: grid; place-items: center;
            background: linear-gradient(135deg, #FFFFFF 0%, #BAE6FD 100%);
            color: var(--navy) !important;
            font-size: 1rem; font-weight: 850; letter-spacing: -.04em;
            box-shadow: 0 10px 22px rgba(0,0,0,.2);
            margin: .5rem 0 1rem;
        }}
        .sidebar-name {{ font-size: 1.08rem; font-weight: 750; color: #fff !important; }}
        .sidebar-role {{ font-size: .78rem; color: #AFC5DB !important; margin-top: .16rem; }}
        .sidebar-foot {{ font-size: .73rem; color: #8FA9C1 !important; line-height: 1.5; }}

        .eyebrow {{
            color: var(--blue); font-size: .77rem; font-weight: 800;
            letter-spacing: .13em; text-transform: uppercase; margin-bottom: .65rem;
        }}
        .hero {{
            position: relative; overflow: hidden;
            background: linear-gradient(125deg, #081A30 0%, #0B2B50 60%, #114E76 100%);
            border-radius: 1.25rem; padding: 3.5rem 3.5rem 3.25rem;
            color: white; box-shadow: 0 22px 55px rgba(11,31,58,.16);
            margin-bottom: 2.25rem;
        }}
        .hero::after {{
            content: ""; position: absolute; width: 360px; height: 360px;
            border-radius: 50%; right: -120px; top: -185px;
            background: radial-gradient(circle, rgba(56,189,248,.30), rgba(56,189,248,0) 68%);
        }}
        .hero h1 {{ color: white; font-size: clamp(2.35rem, 5vw, 4.1rem); line-height: 1.02; margin: 0; max-width: 850px; }}
        .hero .accent {{ color: #7DD3FC; }}
        .hero-copy {{ color: #D5E4F2; font-size: 1.12rem; max-width: 740px; margin: 1.3rem 0 1.5rem; }}
        .hero-meta {{ display: flex; gap: .55rem; flex-wrap: wrap; }}
        .chip {{
            display: inline-flex; align-items: center; padding: .4rem .72rem;
            color: #EAF7FF; background: rgba(255,255,255,.09);
            border: 1px solid rgba(255,255,255,.14); border-radius: 999px;
            font-size: .78rem; font-weight: 650;
        }}

        .section-head {{ margin: 2.2rem 0 1rem; }}
        .section-title {{ color: var(--navy); font-size: 1.62rem; font-weight: 760; letter-spacing: -.025em; }}
        .section-copy {{ color: var(--muted); margin-top: .3rem; max-width: 760px; }}

        .card {{
            height: 100%; background: white; border: 1px solid var(--border);
            border-radius: 1rem; padding: 1.35rem 1.35rem 1.25rem;
            box-shadow: 0 8px 25px rgba(15, 35, 60, .055);
        }}
        .card:hover {{ transform: translateY(-2px); box-shadow: 0 13px 32px rgba(15,35,60,.085); transition: .2s ease; }}
        .card-icon {{
            width: 42px; height: 42px; display: grid; place-items: center;
            background: #EAF4FF; color: var(--blue); border-radius: .8rem;
            font-size: 1.15rem; font-weight: 800; margin-bottom: 1rem;
        }}
        .card h3 {{ font-size: 1.05rem; margin: 0 0 .45rem; }}
        .card p {{ color: var(--muted); font-size: .9rem; line-height: 1.58; margin-bottom: .6rem; }}
        .card-label {{ color: var(--blue); font-size: .72rem; font-weight: 800; text-transform: uppercase; letter-spacing: .08em; }}
        .status {{
            display: inline-flex; border-radius: 999px; padding: .25rem .58rem;
            background: #E8F8F1; color: #147A55; font-size: .68rem; font-weight: 800;
        }}
        .status.planned {{ background: #F1F5F9; color: #5B6879; }}
        .status.prototype {{ background: #FFF5D8; color: #986A00; }}

        .metric-strip {{
            background: var(--surface); border: 1px solid var(--border); border-radius: 1rem;
            padding: 1rem 1.15rem; margin: .65rem 0 1.5rem;
        }}
        [data-testid="stMetric"] {{
            background: white; border: 1px solid var(--border); border-radius: .85rem;
            padding: 1rem 1.05rem; box-shadow: 0 5px 16px rgba(15,35,60,.04);
        }}
        [data-testid="stMetricLabel"] {{ color: var(--muted); }}
        [data-testid="stMetricValue"] {{ color: var(--navy); font-weight: 760; }}

        .notice {{
            background: #EFF8FF; border: 1px solid #BDE3F8; border-left: 4px solid var(--sky);
            border-radius: .8rem; padding: .9rem 1rem; color: #24435F;
            font-size: .86rem; margin: .5rem 0 1rem;
        }}
        .timeline {{ border-left: 2px solid #CFE2F3; margin-left: .55rem; padding-left: 1.45rem; }}
        .timeline-item {{ position: relative; margin-bottom: 1.35rem; }}
        .timeline-item::before {{
            content: ""; position: absolute; width: 10px; height: 10px; border-radius: 50%;
            left: -1.83rem; top: .4rem; background: var(--blue); border: 3px solid #E5F2FF;
        }}
        .timeline-title {{ color: var(--navy); font-weight: 740; }}
        .timeline-copy {{ color: var(--muted); font-size: .88rem; margin-top: .2rem; }}
        .skill-list {{ display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .75rem; }}
        .skill {{
            color: #28445F; background: #EFF5FA; border: 1px solid #D9E6F0;
            border-radius: 999px; padding: .32rem .62rem; font-size: .75rem; font-weight: 650;
        }}

        .contact-panel {{
            border-radius: 1.1rem; background: linear-gradient(135deg, #0B1F3A, #10456E);
            color: white; padding: 2rem; min-height: 100%;
        }}
        .contact-panel h2, .contact-panel h3 {{ color: white; }}
        .contact-panel p {{ color: #C9D9E8; }}
        .contact-row {{ border-top: 1px solid rgba(255,255,255,.12); padding: .9rem 0; color: #E7F2FA; }}
        .contact-muted {{ color: #91ABC2; font-size: .8rem; }}

        .footer {{
            text-align: center; color: #8492A6; font-size: .76rem;
            border-top: 1px solid var(--border); padding-top: 1.25rem; margin-top: 3rem;
        }}

        .stButton > button, .stDownloadButton > button, [data-testid="stLinkButton"] a {{
            border-radius: .65rem; font-weight: 700; border: 1px solid #CBD8E6;
        }}
        div[data-testid="stForm"] {{
            border: 1px solid var(--border); border-radius: 1rem; padding: 1.25rem;
            background: var(--surface);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_heading(kicker: str, title: str, copy: str = "") -> None:
    copy_html = f'<div class="section-copy">{escape(copy)}</div>' if copy else ""
    st.markdown(
        f'<div class="section-head"><div class="eyebrow">{escape(kicker)}</div>'
        f'<div class="section-title">{escape(title)}</div>{copy_html}</div>',
        unsafe_allow_html=True,
    )


def card(icon: str, label: str, title: str, body: str, status: str | None = None) -> None:
    status_html = ""
    if status:
        style = "planned" if status == "Planned" else "prototype" if status == "Prototype" else ""
        status_html = f'<span class="status {style}">{escape(status)}</span>'
    st.markdown(
        f"""
        <div class="card">
            <div class="card-icon">{escape(icon)}</div>
            <div class="card-label">{escape(label)}</div>
            <h3>{escape(title)}</h3>
            <p>{escape(body)}</p>
            {status_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        f'<div class="footer">© {date.today().year} {SITE["name"]} · Built with Python and Streamlit</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Illustrative LFMC data layer — replace these functions during model integration
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_demo_lfmc_predictions() -> pd.DataFrame:
    """Create deterministic, illustrative LFMC predictions for the UI prototype."""
    rng = np.random.default_rng(42)
    sites = pd.DataFrame(
        {
            "site": ["Front Range North", "Front Range South", "Western Slope", "San Luis Valley", "Central Mountains", "Eastern Plains"],
            "region": ["Front Range", "Front Range", "Western Slope", "Southern Colorado", "Central Mountains", "Eastern Plains"],
            "latitude": [40.24, 38.88, 39.08, 37.47, 39.20, 39.15],
            "longitude": [-105.36, -104.83, -108.56, -105.87, -106.83, -102.85],
            "vegetation": ["Shrub", "Grass", "Shrub", "Grass", "Mixed", "Grass"],
        }
    )
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=180, freq="D")
    rows: list[dict] = []
    for idx, site in sites.iterrows():
        seasonal = 18 * np.sin(np.linspace(0, 2.5 * np.pi, len(dates)) + idx * 0.42)
        trend = np.linspace(5, -9, len(dates))
        values = np.clip(92 + seasonal + trend + rng.normal(0, 3.2, len(dates)), 35, 160)
        for day, value in zip(dates, values):
            rows.append({**site.to_dict(), "date": day, "predicted_lfmc": round(float(value), 1)})
    return pd.DataFrame(rows)


def classify_lfmc(value: float) -> str:
    """Prototype display bands only; replace with scientifically validated thresholds."""
    if value < 60:
        return "Low"
    if value < 90:
        return "Moderate"
    return "Higher"


def risk_color(label: str) -> str:
    return {"Low": "#DC5A5A", "Moderate": "#E6A23C", "Higher": "#2E9B70"}.get(label, BLUE)


def plotly_layout(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, Segoe UI, sans-serif", color=INK),
        title_font=dict(size=16, color=NAVY),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    return fig


# -----------------------------------------------------------------------------
# Page renderers
# -----------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown('<div class="brand-mark">DA</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sidebar-name">{SITE["name"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sidebar-role">{SITE["title"]}</div>', unsafe_allow_html=True)
        st.markdown("---")
        labels = [f"{icon}  {name}" for name, icon in NAV_ITEMS.items()]
        selected_label = st.radio("Navigation", labels, label_visibility="collapsed", key="site_nav")
        selected = selected_label.split("  ", 1)[1]
        st.markdown("---")
        st.markdown(
            '<div class="sidebar-foot">Building practical ML systems for environmental intelligence and decision support.</div>',
            unsafe_allow_html=True,
        )
    return selected


def render_home() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow" style="color:#7DD3FC">DATA SCIENTIST · MACHINE LEARNING PRACTITIONER</div>
            <h1>Building models that turn data into <span class="accent">useful decisions.</span></h1>
            <div class="hero-copy">{escape(SITE['tagline'])} This site is home to my portfolio, experiments, and evolving ML applications.</div>
            <div class="hero-meta">
                <span class="chip">Machine Learning</span>
                <span class="chip">Environmental Data Science</span>
                <span class="chip">Meteorology</span>
                <span class="chip">Interactive Analytics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_heading(
        "Welcome",
        "Data science with a clear path to impact",
        "I combine applied machine learning, statistical thinking, and clear communication to build tools that help people understand complex systems.",
    )
    a, b, c = st.columns(3)
    with a:
        card("ML", "Focus", "Applied machine learning", "From structured experiments to deployable prediction workflows and monitoring-ready data products.")
    with b:
        card("↗", "Domain", "Environmental intelligence", "Exploring the intersection of weather, vegetation, wildfire conditions, and decision support.")
    with c:
        card("▦", "Delivery", "Interactive analytics", "Turning model outputs into focused dashboards, maps, and explanations that people can use.")

    section_heading("Selected work", "Featured projects", "A growing portfolio of practical machine learning and environmental analytics projects.")
    left, right = st.columns([1.15, 1])
    with left:
        card(
            "LF",
            "Featured project",
            "Live Fuel Moisture Content prediction",
            "An evolving workflow for producing and visualizing daily LFMC estimates from meteorological and vegetation predictors.",
            "Prototype",
        )
        if st.button("Explore the LFMC dashboard →", type="primary", width="stretch"):
            st.session_state["site_nav"] = "◫  LFMC Dashboard"
            st.rerun()
    with right:
        card(
            "＋",
            "Portfolio",
            "More models coming next",
            "This site is designed to grow with new models, case studies, technical write-ups, and production lessons.",
            "Planned",
        )
        if st.button("View the project portfolio →", width="stretch"):
            st.session_state["site_nav"] = "◇  ML Projects"
            st.rerun()
    footer()


def render_about() -> None:
    section_heading("About", "Curious by nature. Practical by design.")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown(
            """
            ### Hello, I’m Denny.

            I’m a senior data scientist based in Denver, Colorado, with an interest in building machine learning systems that connect rigorous analysis to real operational needs.

            My work sits at the intersection of **data science, machine learning, meteorology, and environmental analytics**. I enjoy the full problem-solving lifecycle: framing a useful question, shaping imperfect data, evaluating models honestly, and presenting results in a way that supports decisions.

            This website is both a professional portfolio and a working lab. Over time, it will host production-ready models, live prediction dashboards, and practical notes from projects in development.
            """
        )
    with right:
        st.markdown(
            """
            <div class="card">
                <div class="card-label">At a glance</div>
                <h3>How I work</h3>
                <p>Thoughtful problem framing, reproducible analysis, transparent model evaluation, and simple interfaces.</p>
                <div class="skill-list">
                    <span class="skill">Python</span><span class="skill">scikit-learn</span>
                    <span class="skill">Pandas</span><span class="skill">MLflow</span>
                    <span class="skill">Streamlit</span><span class="skill">Plotly</span>
                    <span class="skill">Model validation</span><span class="skill">Data visualization</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_heading("Expertise", "What I bring to a project")
    cols = st.columns(3)
    items = [
        ("01", "Model development", "Feature engineering, supervised learning, model comparison, validation, and interpretable outputs."),
        ("02", "Data products", "Reproducible pipelines and focused applications that make model outputs accessible."),
        ("03", "Scientific communication", "Clear visual storytelling, assumptions, limitations, and decision-focused findings."),
    ]
    for col, (icon, title, body) in zip(cols, items):
        with col:
            card(icon, "Capability", title, body)

    section_heading("Interests", "Questions I’m exploring")
    st.markdown(
        """
        <div class="timeline">
            <div class="timeline-item"><div class="timeline-title">Environmental prediction</div><div class="timeline-copy">How can weather and vegetation signals support timely, location-aware environmental estimates?</div></div>
            <div class="timeline-item"><div class="timeline-title">Reliable ML operations</div><div class="timeline-copy">How do we keep daily data, model versions, and predictions observable and reproducible?</div></div>
            <div class="timeline-item"><div class="timeline-title">Human-centered analytics</div><div class="timeline-copy">What is the simplest interface that still communicates uncertainty and supports action?</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    footer()


def render_projects() -> None:
    section_heading(
        "Portfolio",
        "Machine learning projects",
        "Selected projects, prototypes, and future work. Project details will expand as model documentation and repositories are added.",
    )

    filter_col, view_col = st.columns([1, 1])
    with filter_col:
        category = st.selectbox("Filter by focus", ["All projects", "Environmental ML", "Forecasting", "Data applications"])
    with view_col:
        status_filter = st.selectbox("Filter by status", ["All statuses", "Prototype", "Planned"])

    projects = [
        {
            "icon": "LF",
            "category": "Environmental ML",
            "title": "Live Fuel Moisture Content prediction",
            "body": "Daily LFMC estimates designed for interactive exploration by site, region, vegetation type, and time.",
            "status": "Prototype",
        },
        {
            "icon": "WX",
            "category": "Forecasting",
            "title": "Weather-informed feature pipeline",
            "body": "A planned reusable pipeline for retrieving, validating, and transforming meteorological inputs for inference.",
            "status": "Planned",
        },
        {
            "icon": "ML",
            "category": "Data applications",
            "title": "Model monitoring workspace",
            "body": "A planned view for model versions, data freshness, inference health, and performance trends.",
            "status": "Planned",
        },
    ]

    visible = [
        p for p in projects
        if (category == "All projects" or p["category"] == category)
        and (status_filter == "All statuses" or p["status"] == status_filter)
    ]
    if not visible:
        st.info("No projects match both filters yet.")
    else:
        cols = st.columns(3)
        for col, project in zip(cols, visible):
            with col:
                card(project["icon"], project["category"], project["title"], project["body"], project["status"])

    section_heading("Process", "From idea to a useful ML product")
    cols = st.columns(4)
    steps = [
        ("1", "Frame", "Define the user, decision, target, and success criteria."),
        ("2", "Build", "Create a reproducible data and modeling workflow."),
        ("3", "Validate", "Test generalization, error patterns, and limitations."),
        ("4", "Deliver", "Publish focused outputs and monitor the system."),
    ]
    for col, (number, title, body) in zip(cols, steps):
        with col:
            card(number, "Workflow", title, body)
    footer()


def render_lfmc_dashboard() -> None:
    section_heading(
        "Prototype dashboard",
        "Live Fuel Moisture Content predictions",
        "An initial interface for exploring daily LFMC predictions. The production model, preprocessing pipeline, and live data source will be connected in a later phase.",
    )
    st.markdown(
        '<div class="notice"><strong>Illustrative data:</strong> Values on this page are synthetic and included only to demonstrate the interface. They are not operational estimates and should not be used for fire-weather decisions.</div>',
        unsafe_allow_html=True,
    )

    df = load_demo_lfmc_predictions()
    max_date = df["date"].max().date()
    min_date = df["date"].min().date()

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.1, 1, 1])
        with c1:
            region = st.selectbox("Region", ["All regions"] + sorted(df["region"].unique().tolist()))
        with c2:
            vegetation = st.selectbox("Vegetation type", ["All vegetation"] + sorted(df["vegetation"].unique().tolist()))
        with c3:
            window = st.select_slider("History", options=[14, 30, 60, 90, 180], value=60, format_func=lambda x: f"{x} days")

    filtered = df.copy()
    if region != "All regions":
        filtered = filtered[filtered["region"] == region]
    if vegetation != "All vegetation":
        filtered = filtered[filtered["vegetation"] == vegetation]
    cutoff = pd.Timestamp(max_date - timedelta(days=window - 1))
    filtered = filtered[filtered["date"] >= cutoff]

    latest = filtered[filtered["date"] == filtered["date"].max()].copy()
    latest["condition"] = latest["predicted_lfmc"].apply(classify_lfmc)
    current = float(latest["predicted_lfmc"].mean())
    prior_date = filtered["date"].max() - pd.Timedelta(days=7)
    prior_rows = filtered[filtered["date"] == prior_date]
    prior = float(prior_rows["predicted_lfmc"].mean()) if not prior_rows.empty else current

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean predicted LFMC", f"{current:.1f}%", f"{current - prior:+.1f} vs 7 days ago")
    m2.metric("Sites displayed", f"{latest['site'].nunique()}")
    m3.metric("Latest demo date", max_date.strftime("%b %d, %Y"))
    m4.metric("Prototype band", classify_lfmc(current))

    map_col, trend_col = st.columns([1.02, 1.15], gap="large")
    with map_col:
        map_fig = px.scatter_map(
            latest,
            lat="latitude",
            lon="longitude",
            size="predicted_lfmc",
            color="condition",
            color_discrete_map={"Low": risk_color("Low"), "Moderate": risk_color("Moderate"), "Higher": risk_color("Higher")},
            hover_name="site",
            hover_data={"predicted_lfmc": ":.1f", "region": True, "vegetation": True, "latitude": False, "longitude": False, "condition": False},
            size_max=24,
            zoom=4.65,
            center={"lat": 39.0, "lon": -105.55},
            map_style="open-street-map",
            title="Latest site estimates",
        )
        plotly_layout(map_fig, 440)
        st.plotly_chart(map_fig, width="stretch", config={"displayModeBar": False})

    with trend_col:
        daily = filtered.groupby("date", as_index=False)["predicted_lfmc"].mean()
        trend_fig = px.line(daily, x="date", y="predicted_lfmc", markers=False, title="Average LFMC trend")
        trend_fig.update_traces(line=dict(color=BLUE, width=3), fill="tozeroy", fillcolor="rgba(37,99,235,.08)")
        trend_fig.add_hline(y=60, line_dash="dot", line_color="#DC5A5A", annotation_text="Prototype lower band")
        trend_fig.add_hline(y=90, line_dash="dot", line_color="#2E9B70", annotation_text="Prototype higher band")
        trend_fig.update_xaxes(title=None, showgrid=False)
        trend_fig.update_yaxes(title="Predicted LFMC (%)", gridcolor="#E8EEF5")
        plotly_layout(trend_fig, 440)
        st.plotly_chart(trend_fig, width="stretch", config={"displayModeBar": False})

    chart_col, table_col = st.columns([1.05, 1], gap="large")
    with chart_col:
        site_bar = px.bar(
            latest.sort_values("predicted_lfmc"),
            x="predicted_lfmc",
            y="site",
            orientation="h",
            color="condition",
            color_discrete_map={"Low": risk_color("Low"), "Moderate": risk_color("Moderate"), "Higher": risk_color("Higher")},
            title="Latest predictions by site",
            text_auto=".1f",
        )
        site_bar.update_xaxes(title="Predicted LFMC (%)", gridcolor="#E8EEF5")
        site_bar.update_yaxes(title=None)
        plotly_layout(site_bar, 365)
        st.plotly_chart(site_bar, width="stretch", config={"displayModeBar": False})
    with table_col:
        st.markdown("#### Latest records")
        display = latest[["site", "region", "vegetation", "predicted_lfmc", "condition"]].rename(
            columns={"site": "Site", "region": "Region", "vegetation": "Vegetation", "predicted_lfmc": "LFMC (%)", "condition": "Band"}
        )
        st.dataframe(
            display.sort_values("LFMC (%)"),
            width="stretch",
            hide_index=True,
            column_config={"LFMC (%)": st.column_config.NumberColumn(format="%.1f%%")},
        )
        st.download_button(
            "Download filtered demo data",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="illustrative_lfmc_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

    with st.expander("What will be connected in the next phase?"):
        st.markdown(
            """
            - Production model loading and version metadata
            - Reusable preprocessing and feature-engineering pipeline
            - Automated meteorological data retrieval
            - Scheduled daily inference and prediction persistence
            - Scientifically validated display thresholds and uncertainty
            - Observed-versus-predicted performance monitoring
            """
        )
    with st.expander("Prototype data details"):
        st.write(f"Synthetic daily records span {min_date:%b %d, %Y} through {max_date:%b %d, %Y}. A fixed random seed keeps the demo reproducible.")
    footer()


def render_contact() -> None:
    section_heading("Contact", "Let’s connect", "I’m interested in thoughtful conversations about applied machine learning, environmental data, and practical analytics.")
    left, right = st.columns([.9, 1.2], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="contact-panel">
                <div class="eyebrow" style="color:#7DD3FC">PROFESSIONAL CONNECTIONS</div>
                <h2>Start a conversation.</h2>
                <p>Use the form to draft a message. Direct profile links can be added to the site configuration when available.</p>
                <div class="contact-row"><strong>Location</strong><br><span class="contact-muted">{escape(SITE['location'])}</span></div>
                <div class="contact-row"><strong>Focus</strong><br><span class="contact-muted">Data science · Machine learning · Environmental analytics</span></div>
                <div class="contact-row"><strong>Profiles</strong><br><span class="contact-muted">LinkedIn and GitHub links coming soon</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        with st.form("contact_form", clear_on_submit=False):
            name = st.text_input("Your name")
            email = st.text_input("Your email")
            topic = st.selectbox("Topic", ["Professional introduction", "Project collaboration", "Technical discussion", "Other"])
            message = st.text_area("Message", height=150, placeholder="Tell me a little about what you’d like to discuss.")
            submitted = st.form_submit_button("Prepare message", type="primary", width="stretch")
            if submitted:
                if not name.strip() or not email.strip() or not message.strip():
                    st.warning("Please add your name, email, and message.")
                else:
                    st.success("Message drafted. Form delivery will be connected when a contact endpoint is configured.")
                    st.code(f"From: {name}\nEmail: {email}\nTopic: {topic}\n\n{message}", language=None)
        st.caption("Privacy note: This prototype does not transmit or store form submissions.")
    footer()


def main() -> None:
    inject_css()
    page = render_sidebar()

    renderers = {
        "Home": render_home,
        "About Me": render_about,
        "ML Projects": render_projects,
        "LFMC Dashboard": render_lfmc_dashboard,
        "Contact": render_contact,
    }
    renderers[page]()


if __name__ == "__main__":
    main()
