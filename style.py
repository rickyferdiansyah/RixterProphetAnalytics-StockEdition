# style.py - Theme CSS & Styling for RixterProphet Analytics (Dark Mode)

def get_theme_css():
    """Generate CSS untuk tema dark dengan sidebar compact"""
    
    return """
    <style>
    /* ============ DARK MODE BASE ============ */
    .stApp {
        background-color: #0e1117;
    }
    
    .main .block-container {
        background-color: #0e1117;
    }
    
    h1 { color: #4da6ff !important; font-weight: 700 !important; font-size: 2.5rem !important; }
    h2, h3 { color: #e0e0e0 !important; }
    p, li, label, .stCaption, span { color: #b0b0b0 !important; }
    
    /* ============ BUTTON ============ */
    .stButton > button { 
        background: linear-gradient(135deg, #4da6ff 0%, #1f77b4 100%) !important; 
        color: #ffffff !important; 
        border-radius: 10px !important; 
        font-weight: 600 !important; 
        padding: 14px 28px !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(77, 166, 255, 0.25) !important;
        transition: all 0.3s ease !important;
        letter-spacing: 0.5px !important;
    }
    .stButton > button:hover { 
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(77, 166, 255, 0.4) !important;
    }
    
    /* ============ METRICS ============ */
    .stMetric { 
        background: linear-gradient(135deg, #1a1c23 0%, #21242b 100%);
        border-radius: 12px; 
        padding: 18px 15px; 
        border: 1px solid #2d3139;
        box-shadow: 0 2px 8px rgba(0,0,0,0.25);
    }
    .stMetric label { 
        color: #888 !important; 
    }
    .stMetric [data-testid="stMetricValue"] { 
        color: #e0e0e0 !important; 
    }
    .stMetric [data-testid="stMetricDelta"] {
        color: #b0b0b0 !important;
    }
    
    /* ============ DATAFRAME ============ */
    .stDataFrame {
        border: 1px solid #2d3139 !important;
        border-radius: 10px !important;
    }
    .stDataFrame thead th { 
        background: linear-gradient(135deg, #1f77b4 0%, #155a8a 100%) !important; 
        color: white !important;
        font-weight: 600 !important;
        padding: 12px !important;
        border-bottom: 2px solid #155a8a !important;
    }
    .stDataFrame tbody td {
        background-color: #1a1c23 !important;
        color: #d0d0d0 !important;
        border-bottom: 1px solid #2d3139 !important;
    }
    .stDataFrame tbody tr:nth-child(even) td {
        background-color: #21242b !important;
    }
    .stDataFrame tbody tr:hover td {
        background-color: #252830 !important;
    }
    
    /* ============ INPUT FIELDS ============ */
    .stTextInput > div > div, 
    .stDateInput > div > div, 
    .stNumberInput > div > div,
    .stSelectbox > div > div {
        border-radius: 10px !important;
        border: 1.5px solid #2d3139 !important;
        background-color: #1a1c23 !important;
        transition: all 0.3s ease !important;
    }
    .stTextInput input, 
    .stDateInput input, 
    .stNumberInput input, 
    .stSelectbox select,
    .stSelectbox [data-baseweb="select"] {
        color: #e0e0e0 !important;
        background-color: #1a1c23 !important;
    }
    .stTextInput > div > div:focus-within,
    .stDateInput > div > div:focus-within,
    .stNumberInput > div > div:focus-within,
    .stSelectbox > div > div:focus-within {
        border-color: #4da6ff !important;
        box-shadow: 0 0 0 3px rgba(77, 166, 255, 0.1) !important;
    }
    
    /* Selectbox dropdown */
    .stSelectbox [data-baseweb="popover"] {
        background-color: #1a1c23 !important;
    }
    .stSelectbox [data-baseweb="option"] {
        background-color: #1a1c23 !important;
        color: #d0d0d0 !important;
    }
    .stSelectbox [data-baseweb="option"]:hover {
        background-color: #252830 !important;
    }
    
    /* ============ SLIDER ============ */
    .stSlider [role="slider"] {
        background: #4da6ff !important;
    }
    .stSlider > div > div > div > div {
        background: #2d3139 !important;
    }
    .stSlider [data-testid="stThumbValue"] {
        background-color: #4da6ff !important;
        color: white !important;
    }
    
    /* ============ SIDEBAR ============ */
    .stSidebar {
        background: linear-gradient(180deg, #111318 0%, #0c0e12 100%) !important;
        border-right: 1px solid #2d3139 !important;
    }
    .stSidebar .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        padding-left: 0.8rem !important;
        padding-right: 0.8rem !important;
    }
    .stSidebar h1, .stSidebar h2, .stSidebar h3 {
        color: #e0e0e0 !important;
        margin-top: 0.2rem !important;
        margin-bottom: 0.3rem !important;
    }
    .stSidebar label { 
        color: #b0b0b0 !important; 
    }
    .stSidebar .stSelectbox label, 
    .stSidebar .stSlider label, 
    .stSidebar .stTextInput label, 
    .stSidebar .stDateInput label,
    .stSidebar .stNumberInput label { 
        color: #b0b0b0 !important; 
    }
    .stSidebar hr { 
        margin: 0.3rem 0 !important; 
        border-color: #2d3139 !important; 
    }
    .stSidebar .stRadio > div { 
        gap: 0.2rem !important; 
    }
    .stSidebar .stMarkdown { 
        margin-bottom: 0.2rem !important; 
        color: #b0b0b0 !important; 
    }
    .stSidebar .stSelectbox,
    .stSidebar .stSlider,
    .stSidebar .stTextInput,
    .stSidebar .stDateInput,
    .stSidebar .stNumberInput { 
        margin-bottom: 0.3rem !important; 
    }
    .stSidebar .stAlert { 
        margin-top: 0.3rem !important; 
        margin-bottom: 0.3rem !important; 
        padding: 0.5rem !important; 
    }
    .stSidebar .stColumn { 
        padding-left: 0.2rem !important; 
        padding-right: 0.2rem !important; 
    }
    .stSidebar .stCaption { 
        margin-top: 0.3rem !important; 
        color: #666 !important; 
    }
    
    /* ============ PREDICTION TABLE ============ */
    .prediction-table {
        overflow-x: auto; 
        border-radius: 12px; 
        border: 1px solid #2d3139; 
        margin-bottom: 1rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.3);
    }
    .prediction-table table { 
        width: 100%; 
        border-collapse: collapse; 
        background: #1a1c23; 
        font-size: 15px;
        color: #d0d0d0;
    }
    .prediction-table thead th { 
        background: linear-gradient(135deg, #1f77b4 0%, #155a8a 100%); 
        color: white !important; 
        padding: 14px 16px; 
        text-align: left; 
        border-bottom: 2px solid #155a8a; 
        font-weight: 600;
    }
    .prediction-table tbody td { 
        padding: 12px 16px; 
        border-bottom: 1px solid #2d3139;
        color: #d0d0d0;
    }
    .prediction-table tbody tr:nth-child(even) { 
        background: #21242b; 
    }
    .prediction-table tbody tr:hover { 
        background: #252830; 
    }
    
    /* ============ INSIGHT CARDS ============ */
    .insight-card {
        background: linear-gradient(135deg, #1a1c23 0%, #21242b 100%);
        border-left: 5px solid #4da6ff;
        border-radius: 10px;
        padding: 18px 20px;
        margin: 12px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.25);
    }
    .insight-card h4 { 
        color: #4da6ff !important; 
        margin-top: 0 !important; 
        margin-bottom: 8px !important; 
        font-weight: 700 !important; 
    }
    .insight-card p, .insight-card li { 
        color: #b0b0b0 !important; 
        line-height: 1.6 !important; 
        margin-bottom: 4px !important; 
    }
    .insight-card b { 
        color: #e0e0e0 !important; 
    }
    
    .insight-positive { 
        border-left-color: #27ae60 !important; 
    }
    .insight-positive h4 { 
        color: #27ae60 !important; 
    }
    .insight-warning { 
        border-left-color: #f39c12 !important; 
    }
    .insight-warning h4 { 
        color: #f39c12 !important; 
    }
    .insight-danger { 
        border-left-color: #e74c3c !important; 
    }
    .insight-danger h4 { 
        color: #e74c3c !important; 
    }
    
    /* ============ HIGHLIGHT BOXES ============ */
    .highlight-box {
        background: linear-gradient(135deg, #1a2533 0%, #1f2d40 100%);
        border: 2px solid #4da6ff;
        border-radius: 12px;
        padding: 20px 24px;
        margin: 16px 0;
        text-align: center;
    }
    .highlight-box .big-number { 
        font-size: 2.8rem; 
        font-weight: 800; 
        color: #4da6ff; 
        line-height: 1.2; 
    }
    .highlight-box .big-label { 
        font-size: 1rem; 
        color: #888; 
        margin-top: 4px; 
    }
    
    .highlight-up { 
        background: linear-gradient(135deg, #1a2e1f 0%, #1f3525 100%); 
        border-color: #27ae60; 
    }
    .highlight-up .big-number { 
        color: #27ae60; 
    }
    
    .highlight-down { 
        background: linear-gradient(135deg, #2e1a1a 0%, #351f1f 100%); 
        border-color: #e74c3c; 
    }
    .highlight-down .big-number { 
        color: #e74c3c; 
    }
    
    /* ============ SECTION DIVIDER ============ */
    .section-divider {
        height: 4px;
        background: linear-gradient(90deg, #4da6ff 0%, transparent 100%);
        border-radius: 2px;
        margin: 24px 0;
    }
    
    /* ============ NOTE BOX ============ */
    .note-box {
        background: #1a1c23;
        border: 1px solid #3d3520;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 10px 0;
        font-size: 0.9rem;
        color: #b8a040;
    }
    
    /* ============ ALERT BOXES ============ */
    .stAlert {
        background-color: #1a1c23 !important;
        border-color: #2d3139 !important;
        color: #d0d0d0 !important;
    }
    div[data-testid="stSuccess"] { 
        background-color: #1a2e1f !important; 
        border-color: #27ae60 !important; 
    }
    div[data-testid="stError"] { 
        background-color: #2e1a1a !important; 
        border-color: #e74c3c !important; 
    }
    div[data-testid="stWarning"] { 
        background-color: #2e2a1a !important; 
        border-color: #f39c12 !important; 
    }
    div[data-testid="stInfo"] { 
        background-color: #1a2533 !important; 
        border-color: #4da6ff !important; 
    }
    
    /* ============ EXPANDER ============ */
    .streamlit-expanderHeader {
        background-color: #1a1c23 !important;
        color: #d0d0d0 !important;
        border-radius: 8px !important;
    }
    .streamlit-expanderHeader:hover {
        color: #4da6ff !important;
    }
    .streamlit-expanderContent {
        background-color: #1a1c23 !important;
        color: #d0d0d0 !important;
        border: 1px solid #2d3139 !important;
        border-top: none !important;
        border-radius: 0 0 8px 8px !important;
    }
    
    /* ============ CODE BLOCK ============ */
    .stCodeBlock {
        background-color: #111318 !important;
        border: 1px solid #2d3139 !important;
        border-radius: 8px !important;
    }
    .stCodeBlock code {
        color: #d0d0d0 !important;
    }
    
    /* ============ SPINNER ============ */
    .stSpinner > div {
        border-color: #4da6ff !important;
    }
    
    /* ============ PROGRESS BAR ============ */
    .stProgress > div > div > div > div {
        background-color: #4da6ff !important;
    }
    .stProgress > div > div {
        background-color: #2d3139 !important;
    }
    
    /* ============ TOOLTIP ============ */
    [data-testid="stTooltipContent"] {
        background-color: #252830 !important;
        color: #d0d0d0 !important;
        border: 1px solid #2d3139 !important;
    }
    
    /* ============ LINK ============ */
    a {
        color: #4da6ff !important;
    }
    a:hover {
        color: #6dbfff !important;
    }
    
    /* ============ HR ============ */
    hr {
        border-color: #2d3139 !important;
    }
    </style>"""


def apply_plot_style(fig, axes=None):
    """Apply Dark Mode style ke matplotlib figure"""
    bg_color = "#0e1117"
    ax_color = "#1a1c23"
    grid_color = "#2d3139"
    text_color = "#d0d0d0"
    
    fig.patch.set_facecolor(bg_color)
    if axes is None:
        axes = fig.axes
    if not isinstance(axes, (list, tuple)):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor(ax_color)
        ax.grid(True, alpha=0.3, color=grid_color)
        for spine in ax.spines.values():
            spine.set_color("#2d3139")
        ax.tick_params(colors=text_color)
        ax.xaxis.label.set_color(text_color)
        ax.yaxis.label.set_color(text_color)
        ax.title.set_color("#e0e0e0")
        legend = ax.get_legend()
        if legend:
            legend.get_frame().set_facecolor("#1a1c23")
            legend.get_frame().set_edgecolor("#2d3139")
            for text in legend.get_texts():
                text.set_color("#d0d0d0")


def get_insight_card(title, content, variant="default"):
    """Generate HTML for insight card"""
    variant_class = f"insight-{variant}" if variant != "default" else ""
    return f"""
    <div class="insight-card {variant_class}">
        <h4>{title}</h4>
        <div>{content}</div>
    </div>
    """


def get_highlight_box(number, label, trend="neutral"):
    """Generate HTML for highlight/emphasis box"""
    trend_class = ""
    if trend == "up":
        trend_class = "highlight-up"
    elif trend == "down":
        trend_class = "highlight-down"
    
    return f"""
    <div class="highlight-box {trend_class}">
        <div class="big-number">{number}</div>
        <div class="big-label">{label}</div>
    </div>
    """
