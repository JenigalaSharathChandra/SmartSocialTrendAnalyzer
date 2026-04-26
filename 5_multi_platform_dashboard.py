import dash
from dash import dcc, html, Input, Output, State, ctx
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import dash_bootstrap_components as dbc
import json
import os
from datetime import datetime
import time

# --- Configuration ---
CLUSTER_DATA_FILE = "live_cluster_data.csv"
SUMMARIES_FILE = "live_summaries.json"
ENTITIES_FILE = "live_entities.json"
ALERTS_FILE = "live_alerts.json"
AUTHORS_FILE = "live_authors.json"
EVENTS_FILE = "live_events.json"
CONTROL_FILE = "stream_target.txt"

# --- Emotion Colors Mapping ---
EMOTION_COLORS = {
    "joy": "#10b981",       # Green
    "surprise": "#38bdf8",  # Cyan
    "neutral": "#94a3b8",   # Gray
    "sadness": "#6366f1",   # Indigo
    "fear": "#8b5cf6",      # Purple
    "anger": "#ef4444",     # Red
    "disgust": "#f59e0b"    # Orange
}

# --- CSS Variables (STAYING AS IS) ---
theme_css = """
:root {
    --transition-speed: 0.3s;
}

/* DARK THEME */
[data-theme="dark"] {
    --bg-main: #0f172a;      /* Rich Navy */
    --bg-sidebar: #1e293b;   /* Slate Blue */
    --bg-card: #1e293b;
    --text-primary: #f1f5f9; /* Off-white */
    --text-secondary: #94a3b8;
    --text-accent: #38bdf8;  /* Cyan */
    --border-color: #334155;
    --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5);
    --scrollbar-track: #0f172a;
    --scrollbar-thumb: #334155;
}

/* LIGHT THEME (Refined Mint/Emerald) */
[data-theme="light"] {
    --bg-main: #f8fafc;      /* Very Light Slate */
    --bg-sidebar: #f0fdf4;   /* PALE LIGHT GREEN (Mint) */
    --bg-card: #ffffff;      /* Pure White */
    --text-primary: #0f172a; /* Deep Navy text */
    --text-secondary: #475569;
    --text-accent: #059669;  /* Emerald Green Accent */
    --border-color: #bbf7d0; /* Light Green Border */
    --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    --scrollbar-track: #f1f5f9;
    --scrollbar-thumb: #cbd5e1;
}

body {
    margin: 0;
    padding: 0;
    background-color: #0f172a; 
    overflow-x: hidden;
}

#app-wrapper {
    background-color: var(--bg-main);
    color: var(--text-primary);
    transition: background-color var(--transition-speed), color var(--transition-speed);
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    min-height: 100vh;
    z-index: 0;
}

.sidebar {
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-color);
    transition: background-color var(--transition-speed), border-color var(--transition-speed);
}

.content-panel {
    background-color: var(--bg-card);
    border: 1px solid var(--border-color);
    box-shadow: var(--shadow);
    border-radius: 8px;
    padding: 1rem;
    transition: background-color var(--transition-speed), border-color var(--transition-speed);
    /* CRITICAL FIX: Ensure card never overflows its column */
    overflow: hidden; 
}

.nav-link { color: var(--text-secondary); }
.nav-link:hover { color: var(--text-primary); }
.nav-link.active { background-color: var(--text-accent) !important; color: #fff !important; }

h1, h2, h3, h4, h5, h6 { color: var(--text-primary); }
hr { border-color: var(--border-color); opacity: 1; }
label { color: var(--text-secondary); }

/* CUSTOM SCROLLBAR FOR HEADERS */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: var(--scrollbar-track); 
}
::-webkit-scrollbar-thumb {
    background: var(--scrollbar-thumb); 
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: var(--text-secondary); 
}

/* Force header scrolling */
.card-header-scroll {
    white-space: nowrap;
    overflow-x: auto;
    overflow-y: hidden;
    display: block;
    width: 100%;
    /* Max width hack to force flex child to respect parent width */
    min-width: 0; 
}
"""

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.SLATE, dbc.icons.FONT_AWESOME])
app.index_string = app.index_string.replace('</head>', f'<style>{theme_css}</style></head>')

def get_initial_targets():
    default = {"reddit": "technology", "youtube": "Winter Olympics 2026"}
    try:
        with open(CONTROL_FILE, 'r') as f:
            content = f.read().strip()
            try:
                return json.loads(content)
            except:
                return {"reddit": content, "youtube": content}
    except:
        return default

initial_targets = get_initial_targets()

def build_panel(title, content, icon=None):
    return html.Div([
        html.H5([html.I(className=f"{icon} me-2") if icon else None, title], className="mb-3", style={"color": "var(--text-primary)"}),
        content
    ], className="content-panel h-100")

# --- Layout (STAYING AS IS) ---

sidebar_content = html.Div([
    html.H2("Smart Social Trend Analyzer", className="display-8 fw-bold", style={"color": "var(--text-accent)"}),
    html.P("Real-Time Emotion AI", className="small", style={"color": "var(--text-secondary)"}),
    html.Hr(),

    # Theme Switcher
    html.Div([
        dbc.Label("Interface Mode:", className="small fw-bold mb-1"),
        dbc.Switch(id="theme-switch", label="Dark Mode", value=True, className="d-inline-block", style={"cursor": "pointer"})
    ], className="mb-3 p-2 rounded", style={"border": "1px solid var(--border-color)"}),

    html.Hr(),

    # Dual Inputs
    dbc.Label("Reddit Target:", className="small fw-bold"),
    dbc.Input(id='subreddit-input', value=initial_targets.get('reddit', ''), type='text', size="sm", className="mb-2"),
    
    dbc.Label("YouTube Search:", className="small fw-bold"),
    dbc.Input(id='youtube-input', value=initial_targets.get('youtube', ''), type='text', size="sm", className="mb-2"),
    
    dbc.Button("Update Streams", id='submit-button', n_clicks=0, color="primary", size="sm", className="w-100 mb-2"),
    html.Div(id='current-target-text', className="small text-center mb-3", style={"color": "var(--text-secondary)", "fontStyle": "italic"}),

    # Filters
    dbc.Label("Filter View:", className="small fw-bold"),
    dcc.Dropdown(
        id='platform-filter-dropdown',
        options=[{'label': 'All', 'value': 'All'}, {'label': 'Reddit', 'value': 'Reddit'}, {'label': 'YouTube', 'value': 'YouTube'}],
        value='All', clearable=False,
        style={'color': '#000'}
    ),
    
    html.Hr(),
    
    # Navigation
    dbc.Nav([
        dbc.NavLink([html.I(className="fas fa-chart-scatter me-2"), "Overview"], href="#", id="btn-overview", active=True),
        dbc.NavLink([html.I(className="fas fa-heart me-2"), "Emotions"], href="#", id="btn-sentiment"),
        dbc.NavLink([html.I(className="fas fa-microscope me-2"), "Deep Dive"], href="#", id="btn-deepdive"),
        dbc.NavLink([html.I(className="fas fa-bolt me-2"), "Intelligence"], href="#", id="btn-intelligence"),
    ], vertical=True, pills=True),
    
    html.Div([
        html.Hr(),
        html.Small("System Status:", className="text-muted"),
        html.Div(id='status-indicator', children=" ● Online (Emotion Enabled)", style={"color": "var(--text-accent)"})
    ], className="mt-auto")
])

# --- Views (STAYING AS IS) ---

view_overview = html.Div(id="view-overview", children=[
    html.H3("Live Overview", className="mb-4 fw-bold"),
    dbc.Row([dbc.Col(dcc.Graph(id='live-cluster-map', style={'height': '550px'}), width=12)], className="mb-4"),
    dbc.Row([
        dbc.Col(build_panel("Active Topics", html.H2(id='active-topics-text', className="display-4 fw-bold text-success")), width=4),
        dbc.Col(build_panel("Total Comments", html.H2(id='total-comments-text', className="display-4 fw-bold text-primary")), width=4),
        # Emotion Pie Chart
        dbc.Col(build_panel("Emotion Dist.", dcc.Graph(id='emotion-pie-chart', config={'displayModeBar': False}, style={'height': '150px'})), width=4),
    ])
])

view_sentiment = html.Div(id="view-sentiment", style={'display': 'none'}, children=[
    html.H3("Emotion Analysis", className="mb-4 fw-bold"),
    # Emotion Time Series
    build_panel("Emotional Evolution Over Time", dcc.Graph(id='emotion-time-series', style={'height': '600px'})),
    html.Div(className="mb-4"),
    # Platform Sentiment Radar
    build_panel("Platform Divergence: Emotion Radar", dcc.Graph(id='platform-radar-chart', style={'height': '500px'}), "fas fa-spider")
])

view_deepdive = html.Div(id="view-deepdive", style={'display': 'none'}, children=[
    html.H3("Deep Dive: Entities & Authors", className="mb-4 fw-bold"),
    dbc.Row([
        dbc.Col(build_panel("Entity-Emotion Correlation", dcc.Graph(id='entity-emotion-heatmap', style={'height': '500px'}), "fas fa-th"), width=6),
        dbc.Col(build_panel("Topic-Entity Ecosystem", dcc.Graph(id='topic-entity-sunburst', style={'height': '500px'}), "fas fa-sun"), width=6),
    ], className="mb-4"),
    html.Div(id='topic-details-tabs')
])

view_intelligence = html.Div(id="view-intelligence", style={'display': 'none'}, children=[
    html.H3("Intelligence Feed", className="mb-4 fw-bold"),
    dbc.Row([
        dbc.Col(build_panel("Drift Alerts", dbc.ListGroup(id='live-alerts-list', flush=True), "fas fa-bell"), width=6),
        dbc.Col(build_panel("Conversational Events", dbc.ListGroup(id='live-events-list', flush=True), "fas fa-exchange-alt"), width=6),
    ])
])

# --- Main App Structure ---
app.layout = html.Div([
    dcc.Store(id='theme-store', data='dark'),
    html.Div(id='app-wrapper', **{'data-theme': 'dark'}, children=[
        
        # Sidebar
        html.Div(sidebar_content, className="sidebar", style={
            "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "18rem", "padding": "1.5rem", "zIndex": 100, "display": "flex", "flexDirection": "column"
        }),

        # Content
        html.Div(id='page-content', style={"marginLeft": "18rem", "padding": "2rem", "minHeight": "100vh"}, children=[
            view_overview,
            view_sentiment,
            view_deepdive,
            view_intelligence
        ]),
        
        dcc.Interval(id='interval-component', interval=5*1000, n_intervals=0)
    ])
])

# --- Callbacks ---

@app.callback(
    [Output("app-wrapper", "data-theme"), Output("theme-switch", "label")],
    Input("theme-switch", "value")
)
def switch_theme(is_dark):
    return ("dark", "Dark Mode") if is_dark else ("light", "Light Mode")

@app.callback(
    [Output("view-overview", "style"), Output("view-sentiment", "style"), Output("view-deepdive", "style"), Output("view-intelligence", "style")],
    [Input("btn-overview", "n_clicks"), Input("btn-sentiment", "n_clicks"), Input("btn-deepdive", "n_clicks"), Input("btn-intelligence", "n_clicks")]
)
def render_view(b1, b2, b3, b4):
    ctx_id = ctx.triggered_id or "btn-overview"
    show = {'display': 'block'}; hide = {'display': 'none'}
    if ctx_id == "btn-overview": return show, hide, hide, hide
    if ctx_id == "btn-sentiment": return hide, show, hide, hide
    if ctx_id == "btn-deepdive": return hide, hide, show, hide
    return hide, hide, hide, show

@app.callback(
    Output('current-target-text', 'children'),
    Input('submit-button', 'n_clicks'),
    State('subreddit-input', 'value'),
    State('youtube-input', 'value')
)
def update_targets(n, sub, yt):
    if n > 0:
        targets = {"reddit": sub or "AskReddit", "youtube": yt or "technology"}
        with open(CONTROL_FILE, 'w') as f: json.dump(targets, f)
        return f"r/{targets['reddit']} | '{targets['youtube']}'"
    curr = initial_targets
    return f"r/{curr.get('reddit','?')} | '{curr.get('youtube','?')}'"

# --- THE DATA UPDATE CALLBACK (ONLY CHANGE IS HERE) ---

@app.callback(
    [Output('live-cluster-map', 'figure'),
     Output('emotion-time-series', 'figure'),
     Output('emotion-pie-chart', 'figure'),
     Output('platform-radar-chart', 'figure'),
     Output('entity-emotion-heatmap', 'figure'),
     Output('topic-entity-sunburst', 'figure'),
     Output('total-comments-text', 'children'),
     Output('active-topics-text', 'children'),
     Output('topic-details-tabs', 'children'),
     Output('live-alerts-list', 'children'),
     Output('live-events-list', 'children')],
    [Input('interval-component', 'n_intervals'),
     Input('platform-filter-dropdown', 'value'),
     Input('theme-switch', 'value')]
)
def update_data(n, platform_filter, is_dark_mode):
    template = "plotly_dark" if is_dark_mode else "plotly_white"
    font_color = "#f1f5f9" if is_dark_mode else "#1e293b"
    grid_color = "#334155" if is_dark_mode else "#e2e8f0"
    
    empty = px.scatter(title="Waiting for data...", template=template)
    empty.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color=font_color)

    try:
        df = pd.read_csv(CLUSTER_DATA_FILE)
        if 'emotion' not in df.columns or df.empty: raise Exception("No Data")

        # 1. Load Backend Files
        summaries = {}
        if os.path.exists(SUMMARIES_FILE):
            with open(SUMMARIES_FILE, 'r') as f: summaries = json.load(f)
        
        entities, authors = {}, {}
        if os.path.exists(ENTITIES_FILE):
            with open(ENTITIES_FILE, 'r') as f: entities = json.load(f)
        if os.path.exists(AUTHORS_FILE):
            with open(AUTHORS_FILE, 'r') as f: authors = json.load(f)

        try:
            with open(ALERTS_FILE, 'r') as f: alerts = json.load(f)
            with open(EVENTS_FILE, 'r') as f: events = json.load(f)
        except: alerts, events = [], []

        # 2. Filter & Map
        if platform_filter != 'All': df = df[df['platform'] == platform_filter]
        if df.empty: raise Exception("Filtered Empty")

        df['topic_name'] = df['cluster_id'].astype(str).map(summaries).fillna("Analyzing Context...")
        
        map_fig = px.scatter(df, x='x', y='y', color='topic_name', 
                           hover_data={'text': True, 'platform': True}, 
                           template=template)
        map_fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color=font_color)

        # 3. Analytics Charts
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        ts_df = df.set_index('timestamp').resample('30s')['emotion'].value_counts().unstack().fillna(0).cumsum()
        time_fig = px.area(ts_df, template=template, color_discrete_map=EMOTION_COLORS)
        time_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color=font_color)

        pie_fig = px.pie(df, names='emotion', hole=.6, template=template, color_discrete_map=EMOTION_COLORS)
        pie_fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor='rgba(0,0,0,0)', showlegend=False, font_color=font_color)

        # --- NEW VIZ 1: Platform Sentiment Radar ---
        emotions_list = list(EMOTION_COLORS.keys())
        radar_fig = go.Figure()
        for platform_name in ["Reddit", "YouTube"]:
            plat_df = df[df['platform'] == platform_name]
            if plat_df.empty:
                continue
            emo_counts = plat_df['emotion'].value_counts()
            values = [int(emo_counts.get(e, 0)) for e in emotions_list]
            values.append(values[0])  # close the polygon
            radar_fig.add_trace(go.Scatterpolar(
                r=values, theta=emotions_list + [emotions_list[0]],
                fill='toself', name=platform_name,
                opacity=0.6
            ))
        radar_fig.update_layout(
            template=template, paper_bgcolor='rgba(0,0,0,0)',
            font_color=font_color,
            polar=dict(
                bgcolor='rgba(0,0,0,0)',
                radialaxis=dict(visible=True, gridcolor=grid_color),
                angularaxis=dict(gridcolor=grid_color)
            ),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            margin=dict(t=30, b=50, l=60, r=60)
        )

        # --- NEW VIZ 2: Entity-Emotion Heatmap ---
        # Build a matrix: rows = top entities, cols = emotions
        heatmap_rows = []
        for cid, ent_counter in entities.items():
            # Get the emotion for each row that belongs to this cluster
            cluster_df = df[df['cluster_id'] == cid]
            for entity_name, entity_count in ent_counter.items():
                for emo in cluster_df['emotion']:
                    heatmap_rows.append({"entity": entity_name, "emotion": emo})

        if heatmap_rows:
            heat_df = pd.DataFrame(heatmap_rows)
            # Pick top 10 entities by total frequency
            top_entities = heat_df['entity'].value_counts().head(10).index.tolist()
            heat_df = heat_df[heat_df['entity'].isin(top_entities)]
            heat_matrix = heat_df.groupby(['entity', 'emotion']).size().unstack(fill_value=0)
            # Ensure all 7 emotions are columns
            for e in emotions_list:
                if e not in heat_matrix.columns:
                    heat_matrix[e] = 0
            heat_matrix = heat_matrix[emotions_list]
            heatmap_fig = px.imshow(
                heat_matrix.values,
                labels=dict(x="Emotion", y="Entity", color="Count"),
                x=emotions_list, y=heat_matrix.index.tolist(),
                color_continuous_scale="Emrld" if not is_dark_mode else "Teal",
                template=template
            )
            heatmap_fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', font_color=font_color,
                margin=dict(t=10, b=10, l=10, r=10)
            )
        else:
            heatmap_fig = empty

        # --- NEW VIZ 3: Topic-Entity Sunburst ---
        sun_rows = []
        for cid, summary in summaries.items():
            platform_name = cid.split("_")[0]
            ent_counter = entities.get(cid, {})
            top3 = sorted(ent_counter.items(), key=lambda x: x[1], reverse=True)[:3]
            if top3:
                for ent_name, ent_count in top3:
                    sun_rows.append({"platform": platform_name, "topic": summary, "entity": ent_name, "count": ent_count})
            else:
                sun_rows.append({"platform": platform_name, "topic": summary, "entity": "Analyzing...", "count": 1})

        if sun_rows:
            sun_df = pd.DataFrame(sun_rows)
            sunburst_fig = px.sunburst(
                sun_df, path=['platform', 'topic', 'entity'], values='count',
                color='platform',
                color_discrete_map={"Reddit": "#ef4444", "YouTube": "#f59e0b"},
                template=template
            )
            sunburst_fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', font_color=font_color,
                margin=dict(t=10, b=10, l=10, r=10)
            )
        else:
            sunburst_fig = empty

        # 4. Deep Dive Cards (FIXED: Handles String IDs & Sorting)
        cards = []
        # Sorting alphabetically by CID since string IDs (Reddit_1) can't be cast to int
        for cid, summary in sorted(summaries.items()):
            ents = entities.get(cid, {})
            auths = authors.get(cid, {})
            
            # Sort lists by frequency count
            ent_list = [html.Li(f"{k} ({v})") for k, v in sorted(ents.items(), key=lambda x: x[1], reverse=True)[:5]]
            auth_list = [html.Li(f"{k} ({v})") for k, v in sorted(auths.items(), key=lambda x: x[1], reverse=True)[:5]]

            cards.append(dbc.Card([
                dbc.CardHeader(
                    html.Div(f"{summary}", className="card-header-scroll", title=f"{cid}: {summary}"),
                    className="fw-bold", 
                    style={"backgroundColor": "transparent", "borderBottom": "1px solid var(--border-color)", "color": "var(--text-primary)"}
                ),
                dbc.CardBody(dbc.Row([
                    dbc.Col([html.Small("Top Entities", className="text-muted fw-bold"), 
                             html.Ul(ent_list or [html.Li("Processing...")], className="small list-unstyled", style={"color": "var(--text-primary)"})]),
                    dbc.Col([html.Small("Top Authors", className="text-muted fw-bold"), 
                             html.Ul(auth_list or [html.Li("Processing...")], className="small list-unstyled", style={"color": "var(--text-primary)"})])
                ]))
            ], className="content-panel mb-2"))
            
        # 5. Feeds
        alert_items = [dbc.ListGroupItem(a['message'], color="danger", className="mb-1 border-0") for a in reversed(alerts)]
        event_items = [dbc.ListGroupItem(e.get('message', ''), color="info", className="mb-1 border-0") for e in reversed(events)]

        return map_fig, time_fig, pie_fig, radar_fig, heatmap_fig, sunburst_fig, str(len(df)), str(len(summaries)), cards, alert_items, event_items

    except Exception as e:
        print(f"UI Error: {e}")
        return empty, empty, empty, empty, empty, empty, "0", "0", [], [], []

@app.callback([Output("btn-overview", "active"), Output("btn-sentiment", "active"), Output("btn-deepdive", "active"), Output("btn-intelligence", "active")],
              [Input("btn-overview", "n_clicks"), Input("btn-sentiment", "n_clicks"), Input("btn-deepdive", "n_clicks"), Input("btn-intelligence", "n_clicks")])
def set_active_nav(b1, b2, b3, b4):
    cid = ctx.triggered_id or "btn-overview"
    return (cid=="btn-overview"), (cid=="btn-sentiment"), (cid=="btn-deepdive"), (cid=="btn-intelligence")

if __name__ == '__main__':
    app.run(debug=True)