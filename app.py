
import sqlite3

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from cluster_profiles import get_segment_name

from rag.rag_pipeline import (
    ask_rag,
    generate_customer_recommendation,
    generate_segment_insight,
    generate_campaign,
    generate_customer_insight
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CustomerAI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# PREMIUM APPLICATION THEME
# ==========================================================

st.markdown(
    """
    <style>

    /* =========================================
       MAIN BACKGROUND
    ========================================= */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 10%,
                rgba(99,102,241,0.08),
                transparent 30%
            ),
            linear-gradient(
                135deg,
                #f8faff,
                #eef4ff,
                #f5f3ff
            );
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }


    /* =========================================
       SIDEBAR - LIGHT BLUE GRADIENT
    ========================================= */

    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #dceeff 0%,
            #dce8fb 50%,
            #e9e5ff 100%
        ) !important;

        min-width: 290px;
        max-width: 290px;
        border-right: 1px solid #c7d2fe;
    }

    section[data-testid="stSidebar"] > div {
        background: transparent !important;
    }

    [data-testid="stSidebarContent"] {
        background: transparent !important;
    }


    /* =========================================
       APP NAME
    ========================================= */

    section[data-testid="stSidebar"] h1 {
        font-family: "Trebuchet MS", sans-serif !important;
        font-size: 40px !important;
        font-weight: 900 !important;
        letter-spacing: -1.5px !important;
        color: #172554 !important;
        margin-top: 15px !important;
        margin-bottom: 5px !important;
    }


    /* =========================================
       APP TAGLINE
    ========================================= */

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        font-family: Georgia, serif !important;
        font-size: 14px !important;
        font-style: italic !important;
        font-weight: 600 !important;
        color: #514a8a !important;
        line-height: 1.5 !important;
    }


    /* =========================================
       NAVIGATION HEADING
    ========================================= */

    .nav-heading {
        color: #4338a8 !important;
        font-size: 12px !important;
        font-weight: 900 !important;
        letter-spacing: 2px !important;
        margin-top: 30px !important;
        margin-bottom: 18px !important;
    }


    /* =========================================
       NAVIGATION RADIO BUTTONS
    ========================================= */

    section[data-testid="stSidebar"] .stRadio > label {
        display: none !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 12px !important;
    }

    /* Individual navigation item */

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        min-height: 58px !important;
        padding: 14px 16px !important;
        border-radius: 13px !important;

        background: rgba(255,255,255,0.60) !important;

        border: 1px solid #d5ddf4 !important;

        transition: all 0.2s ease !important;
    }


    /* FORCE ALL NAVIGATION TEXT TO BE VISIBLE */

    section[data-testid="stSidebar"] div[role="radiogroup"] label p,
    section[data-testid="stSidebar"] div[role="radiogroup"] label span,
    section[data-testid="stSidebar"] div[role="radiogroup"] label div,
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        color: #24345c !important;
        font-size: 18px !important;
        font-weight: 750 !important;
    }


    /* HOVER EFFECT */

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #c7d8f8 !important;
        border-color: #818cf8 !important;
        transform: translateX(4px);
    }


    /* SELECTED PAGE BACKGROUND */

    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(
            90deg,
            #6366f1,
            #818cf8
        ) !important;

        border: 1px solid #6366f1 !important;
        box-shadow: 0 5px 16px rgba(79,70,229,0.20);
    }


    /* SELECTED PAGE TEXT */

    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked),
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p,
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) span,
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) div {
        color: #ffffff !important;
        font-size: 18px !important;
        font-weight: 800 !important;
    }


    /* =========================================
       RADIO BUTTON COLOR
    ========================================= */

    section[data-testid="stSidebar"] div[role="radiogroup"] input {
        accent-color: #6366f1 !important;
    }


    /* =========================================
       MAIN PAGE HEADINGS
    ========================================= */

    h1 {
        color: #172554 !important;
        font-weight: 850 !important;
        letter-spacing: -0.8px;
    }

    h2 {
        color: #1e293b !important;
        font-weight: 800 !important;
    }

    h3 {
        color: #334155 !important;
        font-weight: 750 !important;
    }


    /* =========================================
       METRIC CARDS
    ========================================= */

    div[data-testid="metric-container"] {
        background: rgba(255,255,255,0.95);
        border: 1px solid #e0e7ff;
        border-radius: 17px;
        padding: 19px;
        box-shadow: 0 8px 25px rgba(30,41,59,0.06);
        transition: all 0.2s ease;
    }

    div[data-testid="metric-container"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 13px 30px rgba(79,70,229,0.13);
    }

    div[data-testid="metric-container"] label {
        color: #64748b !important;
        font-weight: 650 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #4338ca !important;
        font-weight: 850 !important;
    }


    /* =========================================
       BUTTONS
    ========================================= */

    .stButton > button {
        background: linear-gradient(
            90deg,
            #6366f1,
            #818cf8
        ) !important;

        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        min-height: 45px;
        font-weight: 750 !important;
        transition: all 0.2s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(79,70,229,0.25);
    }


    /* =========================================
       INPUTS
    ========================================= */

    .stNumberInput input,
    .stTextInput input,
    .stTextArea textarea {
        background: white !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }

    .stNumberInput input:focus,
    .stTextArea textarea:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 2px rgba(99,102,241,0.15) !important;
    }


    /* =========================================
       SELECT BOX
    ========================================= */

    div[data-baseweb="select"] > div {
        border-radius: 10px !important;
        border-color: #cbd5e1 !important;
        background: white !important;
    }


    /* =========================================
       TABLES
    ========================================= */

    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
    }


    /* =========================================
       ALERTS AND EXPANDERS
    ========================================= */

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    div[data-testid="stExpander"] {
        background: rgba(255,255,255,0.85);
        border: 1px solid #e2e8f0;
        border-radius: 13px;
    }

    hr {
        border-color: #e2e8f0 !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# DATABASE
# ==========================================================

conn = sqlite3.connect(
    "customers.db",
    check_same_thread=False
)

cursor = conn.cursor()


# ==========================================================
# LOAD DATASET AND MODEL
# ==========================================================

df = pd.read_csv("mall_customers.csv")

features = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

X = df[features]

X_scaled = scaler.transform(X)

df["Cluster"] = kmeans.predict(X_scaled)


# ==========================================================
# DEMOGRAPHIC COLUMN
# ==========================================================

if "Genre" in df.columns:
    demographic_column = "Genre"
elif "Gender" in df.columns:
    demographic_column = "Gender"
else:
    demographic_column = None


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Normal Streamlit text: no visible HTML code box

    st.title("CustomerAI")

    st.caption("AI Customer Intelligence Platform")

    st.markdown(
        '<div class="nav-heading">MAIN MENU</div>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Navigation",
        [
            "📊  Dashboard",
            "🔮  Prediction",
            "📈  Analytics",
            "📜  History",
            "🤖  Ask CustomerAI"
        ],
        label_visibility="collapsed"
    )

    if "Dashboard" in selected_page:
        page = "Dashboard"
    elif "Prediction" in selected_page:
        page = "Prediction"
    elif "Analytics" in selected_page:
        page = "Analytics"
    elif "History" in selected_page:
        page = "History"
    else:
        page = "Ask CustomerAI"


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    st.title("Customer Intelligence Dashboard")

    st.caption(
        "Understand customer behavior and discover meaningful customer segments."
    )

    st.divider()

    total_customers = len(df)
    avg_income = df["Annual Income (k$)"].mean()
    avg_spending = df["Spending Score (1-100)"].mean()
    total_segments = df["Cluster"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("👥 Total Customers", total_customers)
    c2.metric("💰 Average Income", f"{avg_income:.1f} k$")
    c3.metric("🛍️ Average Spending", f"{avg_spending:.1f}")
    c4.metric("🎯 Segments", total_segments)

    st.markdown("### 📊 Customer Segmentation")

    chart1, chart2 = st.columns(2)

    with chart1:

        hover_columns = [
            col for col in ["CustomerID", "Age", demographic_column]
            if col is not None and col in df.columns
        ]

        fig = px.scatter(
            df,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Cluster",
            hover_data=hover_columns,
            title="Income vs Spending Behavior",
            template="plotly_white",
            color_continuous_scale="Viridis"
        )

        fig.update_layout(height=430)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with chart2:

        segment_counts = (
            df.groupby("Cluster")
            .size()
            .reset_index(name="Customer Count")
        )

        segment_counts["Segment"] = segment_counts["Cluster"].apply(
            lambda x: get_segment_name(df, x)
        )

        fig = px.bar(
            segment_counts,
            x="Segment",
            y="Customer Count",
            color="Segment",
            title="Customer Distribution",
            template="plotly_white"
        )

        fig.update_layout(
            height=430,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("### ✨ Quick Insights")

    q1, q2, q3 = st.columns(3)

    q1.info(f"📈 {total_customers} customers are available for analysis.")

    q2.info(f"💰 Average income is {avg_income:.1f} k$.")

    q3.info(f"🎯 The model identifies {total_segments} segments.")

    with st.expander("🗂️ Explore Customer Dataset"):

        display_df = df.copy()

        display_df["Segment"] = display_df["Cluster"].apply(
            lambda x: get_segment_name(df, x)
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


# ==========================================================
# PREDICTION
# ==========================================================

elif page == "Prediction":

    st.title("🔮 Customer Prediction")

    st.caption(
        "Enter customer details to predict a segment and receive an AI-powered marketing recommendation."
    )

    st.divider()

    st.markdown("### 👤 Customer Information")

    c1, c2 = st.columns(2)

    with c1:

        income = st.number_input(
            "Annual Income (k$)",
            min_value=0.0,
            value=None,
            placeholder="Enter annual income",
            step=1.0
        )

    with c2:

        score = st.number_input(
            "Spending Score (1-100)",
            min_value=0.0,
            max_value=100.0,
            value=None,
            placeholder="Enter spending score",
            step=1.0
        )

    if st.button(
        "🚀 Predict Customer Segment",
        use_container_width=True
    ):

        if income is None or score is None:

            st.warning("Please enter both customer values.")

        else:

            customer_data = pd.DataFrame(
                [[income, score]],
                columns=features
            )

            customer_scaled = scaler.transform(customer_data)

            cluster_id = int(
                kmeans.predict(customer_scaled)[0]
            )

            cluster_label = get_segment_name(df, cluster_id)

            st.session_state["predicted_income"] = income
            st.session_state["predicted_score"] = score
            st.session_state["predicted_segment"] = cluster_label

            cursor.execute(
                """
                INSERT INTO customers
                (annual_income, spending_score, cluster)
                VALUES (?, ?, ?)
                """,
                (income, score, cluster_label)
            )

            conn.commit()

            st.success(f"🎯 Predicted Segment: {cluster_label}")

            st.markdown("### 📌 Customer Profile")

            p1, p2, p3 = st.columns(3)

            p1.metric("Annual Income", f"{income:g} k$")
            p2.metric("Spending Score", f"{score:g}/100")
            p3.metric("Predicted Segment", cluster_label)

            st.markdown("### 🤖 AI Marketing Recommendation")

            with st.spinner("Generating personalized recommendation..."):

                recommendation, sources = generate_customer_recommendation(
                    income,
                    score,
                    cluster_label
                )

            st.info(recommendation)

            st.markdown("### 📚 Knowledge Sources")

            for source in sources:

                with st.expander(f"📄 {source['filename']}"):

                    st.write(source["text"])

                    st.caption(
                        f"Similarity score: {source['distance']:.4f}"
                    )

    if "predicted_segment" in st.session_state:

        st.divider()

        st.markdown("### 🔎 AI Customer Insight")

        if st.button(
            "✨ Analyze This Customer",
            use_container_width=True
        ):

            with st.spinner("Analyzing customer behavior..."):

                insight = generate_customer_insight(
                    st.session_state["predicted_income"],
                    st.session_state["predicted_score"],
                    st.session_state["predicted_segment"]
                )

            st.info(insight)


# ==========================================================
# ANALYTICS
# ==========================================================

elif page == "Analytics":

    st.title("📊 Customer Analytics")

    st.caption(
        "Explore behavioral patterns and AI-powered business insights."
    )

    st.divider()

    cluster_profiles = (
        df.groupby("Cluster")[features]
        .mean()
        .reset_index()
    )

    cluster_profiles["Segment"] = cluster_profiles["Cluster"].apply(
        lambda x: get_segment_name(df, x)
    )

    customer_counts = (
        df.groupby("Cluster")
        .size()
        .reset_index(name="Customer Count")
    )

    cluster_profiles = cluster_profiles.merge(
        customer_counts,
        on="Cluster"
    )

    selected_segment = st.selectbox(
        "🎯 Select a customer segment",
        cluster_profiles["Segment"].tolist()
    )

    selected_row = cluster_profiles[
        cluster_profiles["Segment"] == selected_segment
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "👥 Customers",
        int(selected_row["Customer Count"])
    )

    b.metric(
        "💰 Average Income",
        f"{selected_row['Annual Income (k$)']:.1f} k$"
    )

    c.metric(
        "🛍️ Average Spending",
        f"{selected_row['Spending Score (1-100)']:.1f}"
    )

    st.markdown("### 📋 Segment Profiles")

    st.dataframe(
        cluster_profiles,
        use_container_width=True,
        hide_index=True
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        fig1 = px.bar(
            cluster_profiles,
            x="Segment",
            y="Annual Income (k$)",
            color="Segment",
            title="Average Annual Income",
            template="plotly_white"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with chart2:

        fig2 = px.bar(
            cluster_profiles,
            x="Segment",
            y="Spending Score (1-100)",
            color="Segment",
            title="Average Spending Score",
            template="plotly_white"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    fig3 = px.pie(
        cluster_profiles,
        names="Segment",
        values="Customer Count",
        hole=0.5,
        title="Customer Distribution",
        template="plotly_white"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.divider()

    st.markdown("### 🤖 AI Segment Insight")

    if st.button("✨ Generate AI Insight", use_container_width=True):

        with st.spinner("Generating segment insight..."):

            insight = generate_segment_insight(
                selected_segment,
                selected_row["Annual Income (k$)"],
                selected_row["Spending Score (1-100)"],
                selected_row["Customer Count"]
            )

        st.info(insight)

    st.divider()

    st.markdown("### 📢 AI Campaign Generator")

    st.caption(
        "Generate a targeted marketing campaign for the selected segment."
    )

    if st.button(
        "🚀 Generate Marketing Campaign",
        use_container_width=True
    ):

        with st.spinner("Creating marketing campaign..."):

            campaign = generate_campaign(
                selected_segment,
                selected_row["Annual Income (k$)"],
                selected_row["Spending Score (1-100)"],
                selected_row["Customer Count"]
            )

        st.info(campaign)


# ==========================================================
# HISTORY
# ==========================================================

elif page == "History":

    st.title("📜 Prediction History")

    st.caption(
        "Review and export previously analyzed customer predictions."
    )

    st.divider()

    history_data = pd.read_sql_query(
        """
        SELECT *
        FROM customers
        ORDER BY id DESC
        """,
        conn
    )

    if history_data.empty:

        st.info("📭 No customer predictions recorded yet.")

    else:

        h1, h2, h3 = st.columns(3)

        h1.metric("Total Predictions", len(history_data))

        h2.metric(
            "Average Income",
            f"{history_data['annual_income'].mean():.1f} k$"
        )

        h3.metric(
            "Average Spending",
            f"{history_data['spending_score'].mean():.1f}"
        )

        st.markdown("### 🔎 Filter Predictions")

        segments = ["All Segments"] + sorted(
            history_data["cluster"].dropna().unique().tolist()
        )

        selected = st.selectbox(
            "Choose customer segment",
            segments
        )

        filtered = history_data.copy()

        if selected != "All Segments":

            filtered = filtered[
                filtered["cluster"] == selected
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Export Prediction History",
            data=filtered.to_csv(index=False),
            file_name="customerai_history.csv",
            mime="text/csv"
        )


# ==========================================================
# ASK CUSTOMERAI
# ==========================================================

elif page == "Ask CustomerAI":

    st.title("🤖 Ask CustomerAI")

    st.caption(
        "Ask questions about customer segments, behavior and marketing strategies."
    )

    st.divider()

    st.markdown("### 💬 Your Question")

    question = st.text_area(
        "Question",
        
        height=130,
        label_visibility="collapsed"
    )

    if st.button(
        "✨ Ask CustomerAI",
        use_container_width=True
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner(
                "Retrieving knowledge and generating your answer..."
            ):

                answer, results = ask_rag(question)

            st.markdown("### 💡 CustomerAI Answer")

            st.info(answer)

            st.divider()

            st.markdown("### 📚 Sources Used")

            for result in results:

                with st.expander(f"📄 {result['filename']}"):

                    st.write(result["text"])

                    st.caption(
                        f"Similarity score: {result['distance']:.4f}"
                    )


# ==========================================================
# CLOSE DATABASE
# ==========================================================

conn.close()
