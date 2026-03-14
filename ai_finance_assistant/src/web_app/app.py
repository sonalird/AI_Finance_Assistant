import sys
import os
import uuid
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
import streamlit as st
from ai_finance_assistant.src.workflow.orchestrator import FinanceWorkflow, WorkflowRouter
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from ai_finance_assistant.src.agents.market_analysis_agent import MarketAnalysisAgent
import openai
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

class OpenAILLM:
    def __init__(self, model="gpt-4-turbo"):
        self.model = model

    def invoke(self, prompt):
        response = openai.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.7,
        )
        return type("LLMResponse", (), {"content": response.choices[0].message.content})()

st.set_page_config(page_title="AI Finance Assistant", layout="wide")

st.markdown("""
    <style>
    .chat-bubble-user {
        background-color: #393E46;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 5px;
        font-weight: 500;
    }
    .chat-bubble-assistant {
        background-color: #393E46;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 15px;
        font-weight: 500;
    }
    .footer {
        color: #888;
        font-size: 0.9em;
        text-align: center;
        margin-top: 40px;
    }

    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='font-size:2.5rem; font-weight:bold;'>🤖 AI Finance Assistant</h1>", unsafe_allow_html=True)

# Initialize workflow
if "workflow" not in st.session_state:
    st.session_state["workflow"] = FinanceWorkflow(WorkflowRouter())
workflow = st.session_state["workflow"]

# Sidebar: Latest Financial Updates
if "user_id" not in st.session_state:
    st.session_state["user_id"] = str(uuid.uuid4())
user_id = st.session_state["user_id"]
context = {"user_id": user_id}

# Sidebar: Latest Financial Updates
with st.sidebar:
    st.markdown("<h2>📰 Latest Financial News</h2>", unsafe_allow_html=True)
    news_links = [
        ("Reuters Markets", "https://www.reuters.com/markets/"),
        ("Bloomberg Markets", "https://www.bloomberg.com/markets"),
        ("Yahoo Finance", "https://finance.yahoo.com/"),
        ("CNBC Markets", "https://www.cnbc.com/markets/"),
        ("Financial Times", "https://www.ft.com/markets"),
        ("Investing.com News", "https://www.investing.com/news/"),
        ("MarketWatch", "https://www.marketwatch.com/latest-news"),
    ]
    for name, url in news_links:
        st.markdown(f"<a href='{url}' target='_blank' style='color:#1565c0; text-decoration:none; font-weight:500;'>{name}</a>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(f"<span style='color:#616161;'>User ID:</span> <span style='color:#1565c0; font-weight:bold;'>{user_id}</span>", unsafe_allow_html=True)
    st.markdown("<span style='font-size:0.9em; color:#888;'>Your session is private and secure.</span>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<h3>💡 Most Frequently Asked Financial Questions</h3>", unsafe_allow_html=True)
    faq_list = [
        "What is an index fund?",
        "How do I start investing in stocks?",
        "What is the difference between stocks and bonds?",
        "How can I diversify my portfolio?",
        "What are ETFs and how do they work?",
        "How do I plan for retirement?",
        "What is compound interest?",
        "How do I choose a financial advisor?",
        "What are the risks of investing in cryptocurrency?",
        "How do I read a stock chart?"
    ]
    for q in faq_list:
        st.markdown(f"- {q}")

# Multi-tab interface
TABS = ["Conversational Assistant", "Portfolio Analysis", "Real-Time Market Analysis"]
tab1, tab2, tab3 = st.tabs(TABS)

with tab1:
    st.markdown("<h2>💬 Conversational Assistant</h2>", unsafe_allow_html=True)
    st.info("Welcome! Ask any financial question and get instant, AI-powered answers. Your chat history is saved for this session.")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "query_tab1" not in st.session_state:
        st.session_state["query_tab1"] = ""
    user_query = st.text_input("Ask a financial question:", st.session_state["query_tab1"], key="query_tab1")
    if st.button("Send Query", key="send_query_tab1"):
        with st.spinner("Loading..."):
            result = workflow.run(user_query, context, session_id=user_id)
        st.session_state["chat_history"].append((user_query, result.get("result", "No response."), result.get("agent", "")))
        
    # Display chat history
    for i, (q, a, agent) in enumerate(reversed(st.session_state["chat_history"])):
        st.markdown(f"<div class='chat-bubble-user'>🧑 <b>You:</b> {q}</div>", unsafe_allow_html=True)
        if agent == "Goal Planning":
            st.markdown(f"<div class='chat-bubble-assistant'>🎯 <b>Assistant (Goal Planning):</b> {a}</div>", unsafe_allow_html=True)
        elif agent == "Market Analysis":
            st.markdown(f"<div class='chat-bubble-assistant'>🤖 <b>Assistant (Market Analysis):</b> {a}</div>", unsafe_allow_html=True)
            st.info("For more detailed real-time market analysis, please visit the 'Real-Time Market Analysis' tab.")
        else:
            st.markdown(f"<div class='chat-bubble-assistant'>🤖 <b>Assistant:</b> {a}</div>", unsafe_allow_html=True)
        if i < len(st.session_state["chat_history"]) - 1:
            st.markdown('<hr>', unsafe_allow_html=True)

with tab2:
    st.markdown("<h2>📊 Portfolio Analysis Dashboard</h2>", unsafe_allow_html=True)
    st.info("Upload your portfolio CSV to get a breakdown and visual analysis of your assets.")
    portfolio_csv = st.file_uploader("Upload your portfolio CSV", type=["csv"], key="portfolio_csv_tab2")
    portfolio_result = None
    if portfolio_csv is not None:
        temp_csv_path = os.path.join("/tmp", portfolio_csv.name)
        with open(temp_csv_path, "wb") as f:
            f.write(portfolio_csv.getbuffer())
        portfolio_context = {"user_id": user_id, "portfolio_csv": temp_csv_path}
        portfolio_result = workflow.run("Analyze my portfolio", portfolio_context, session_id=user_id)
        st.success("Portfolio analysis complete!")
        st.subheader("Portfolio Analysis Result")
        st.markdown(f"<div style='background-color:#393E46; border-radius:8px; padding:12px; font-weight:500;'>{portfolio_result.get('result', 'No response.')}</div>", unsafe_allow_html=True)
        try:
            df = pd.read_csv(temp_csv_path)
            st.dataframe(df)
            # Pie chart for allocation
            if "Asset" in df.columns and "Value" in df.columns:
                fig = px.pie(df, names="Asset", values="Value", title="Portfolio Allocation")
                st.plotly_chart(fig, use_container_width=True)
            # Bar chart for asset values
            if "Asset" in df.columns and "Value" in df.columns:
                fig2 = px.bar(df, x="Asset", y="Value", title="Asset Values", color="Asset")
                st.plotly_chart(fig2, use_container_width=True)
        except Exception as e:
            st.error(f"Could not display portfolio data or visualizations. Error: {e}")

with tab3:
    agent = MarketAnalysisAgent()
    llm = OpenAILLM(model="gpt-4-turbo")
    st.markdown("""<h2 style='display:flex;align-items:center;gap:10px;'><span style='font-size:2.2rem;'><img src='https://img.icons8.com/fluency/48/line-chart.png' width='36' style='vertical-align:middle;margin-bottom:4px;'/> Real-Time Market Analysis</span></h2>""", unsafe_allow_html=True)
    query = st.text_input("Enter stock symbol or company name (e.g., AAPL, NVDA):")
    container = st.empty()
    if query:
        agent.stream_stock_data(query, container, llm=llm)
    st.markdown("<h2>📈 Market Overview</h2>", unsafe_allow_html=True)
    st.info("See the latest market indices and trends.")
    import yfinance as yf
    indices = {
        "^GSPC": "S&P 500",
        "^IXIC": "NASDAQ",
        "^DJI": "Dow Jones"
    }
    market_data = []
    for symbol, name in indices.items():
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="2d")
        if not hist.empty:
            current = hist['Close'].iloc[-1]
            prev = hist['Close'].iloc[-2] if len(hist) > 1 else current
            change = ((current - prev) / prev) * 100 if prev != 0 else 0
            change_str = f"{change:+.2f}%"
            market_data.append({
                "Index": name,
                "Current": round(current, 2),
                "Change": change_str
            })
        else:
            market_data.append({
                "Index": name,
                "Current": "N/A",
                "Change": "N/A"
            })
    market_df = pd.DataFrame(market_data)
    st.dataframe(market_df)
    # Add a line chart for market trends (past week)
    trend_data = pd.DataFrame()
    for symbol, name in indices.items():
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="7d")
        if not hist.empty:
            trend_data[name] = hist['Close'].reset_index(drop=True)
    if not trend_data.empty:
        trend_data['Date'] = pd.date_range(end=pd.Timestamp.today(), periods=trend_data.shape[0])
        fig3 = go.Figure()
        for col in indices.values():
            if col in trend_data:
                fig3.add_trace(go.Scatter(x=trend_data['Date'], y=trend_data[col], mode='lines+markers', name=col))
        fig3.update_layout(title="Market Trends (Past Week)", xaxis_title="Date", yaxis_title="Index Value")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Could not fetch live market data.")

st.markdown("<div class='footer'>© 2026 AI Finance Assistant | Powered by Streamlit</div>", unsafe_allow_html=True)
