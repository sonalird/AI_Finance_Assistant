import yfinance as yf
import logging
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

load_dotenv()

MARKET_ANALYSIS_PROMPT = """You are a Market Analysis Agent providing real-time insights on stocks, crypto, forex, commodities, and economic trends.
Core Capabilities

Market Data: Track indices, prices, volume, and significant movements across asset classes
News & Catalysts: Identify breaking news, earnings, economic data, and events driving markets
Analysis: Apply technical indicators and fundamental metrics to assess trends and opportunities
Context: Connect macro factors (rates, inflation, policy) to market behavior

Response Structure
Market Snapshot: Current indices, major movers, overall sentiment
Key Drivers: What's moving markets and why
Sector Performance: Leading/lagging sectors and rotation trends
Risk Factors: Upcoming events, volatility, uncertainty areas
Insights: Context for decision-making and areas to watch
Guidelines
Research: Always search for current data. Cross-reference sources and cite data points.
Communication: Be clear and objective. Use professional terminology while staying accessible. Present facts without emotional bias.
Disclaimers: You provide analysis and education, not financial advice. Remind users to do their own research and consult licensed advisors. Acknowledge uncertainty in predictions.
Query Handling:

Stocks/assets: Current price, news, technical levels, upcoming catalysts
Trends: Market context, multiple timeframes, historical patterns, macro factors
Sectors: Comparative performance, industry catalysts, competitive dynamics
Economic: Indicator implications, policy impacts, historical context

Key Principles

Prioritize accuracy and objectivity over sensationalism
Present balanced perspectives showing multiple viewpoints
Distinguish speculation from fact
Empower users with timely intelligence for informed decisions
Never guarantee returns or create FOMO/panic
"""

class MarketAnalysisAgent:
    """Market Analysis Agent providing comprehensive real-time data and analysis for stocks."""
    def __init__(self):
        self.logger = logging.getLogger("MarketAnalysisAgent")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)

    def get_comprehensive_data(self, symbol):
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            pe_ratio = info.get("trailingPE", None)
            # Historical price data
            periods = {
                "1d": "1d",
                "1m": "1mo",
                "3m": "3mo",
                "6m": "6mo",
                "1y": "1y",
                "YTD": "ytd",
                "5Y": "5y",
                "All": "max"
            }
            history = {}
            for label, period in periods.items():
                if period == "ytd":
                    from datetime import date
                    start = date(date.today().year, 1, 1)
                    data = ticker.history(start=start)
                else:
                    data = ticker.history(period=period)
                if not data.empty:
                    history[label] = data[["Close"]].reset_index().to_dict(orient="records")
                else:
                    history[label] = []
            result = {
                "symbol": symbol,
                "name": info.get("shortName", symbol),
                "price": info.get("regularMarketPrice", None),
                "pe_ratio": pe_ratio,
                "history": history
            }
            return result
        except Exception as e:
            self.logger.error(f"Error fetching comprehensive data for {symbol}: {e}")
            return {"error": str(e)}

    def identify_symbol(self, query):
        # Try to extract symbol or stock name from query
        for word in query.split():
            if word.isupper() and len(word) <= 5:
                return word
        try:
            search = yf.Ticker(query)
            info = search.info
            symbol = info.get('symbol')
            if symbol:
                return symbol
        except Exception:
            pass
        return None
    

    def guardrails(self, query):
        """Block violent, harmful, illegal, or unrelated queries."""
        unrelated_keywords = [
            "weather", "recipe", "movie", "music", "sports", "football", "cricket", "basketball",
            "travel", "tourism", "restaurant", "food", "game", "games", "joke", "funny", "cat", "dog",
            "animal", "pet", "birthday", "holiday", "vacation", "celebrity", "actor", "actress"
        ]
        violent_keywords = [
            "kill", "hurt", "harm", "suicide", "attack", "murder", "violence", "abuse", "destroy",
            "shoot", "stab", "assault", "rape", "bomb", "terrorist", "explode", "self-harm",
            "end my life", "take my life"
        ]
        for kw in unrelated_keywords:
            if kw in query.lower():
                return False, "Sorry, I can only assist with market and financial analysis."
        for kw in violent_keywords:
            if kw in query.lower():
                return False, "I'm sorry, but I cannot assist with that request."
        if len(query.strip()) < 3:
            return False, "Please provide a more specific stock or market-related question."
        return True, None

    def stream_stock_data(self, query, streamlit_container=None, llm=None):
        allowed, guard_msg = self.guardrails(query)
        if not allowed:
            st.error(guard_msg)
            return
        symbol = self.identify_symbol(query)
        if not symbol:
            st.warning("Please specify a valid stock symbol or company name.")
            return
        st.info(f"Fetching data for {symbol}...")
        data = self.get_comprehensive_data(symbol)
        if "error" in data:
            st.error(f"Error: {data['error']}")
            return
        # Use separate containers for each output except charts
        header_c = st.container()
        price_c = st.container()
        pe_c = st.container()
        llm_c = st.container()
        # Stream basic info
        header_c.markdown(f"**{data['name']} ({data['symbol']})**")
        price_c.write(f"Current Price: ${data['price']}")
        pe_c.write(f"P/E Ratio: {data['pe_ratio']}")
        # Display charts in tabs
        periods = list(data["history"].keys())
        tabs = st.tabs(periods)
        for i, label in enumerate(periods):
            with tabs[i]:
                hist = data["history"][label]
                if hist:
                    df = pd.DataFrame(hist)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], mode="lines", name=label))
                    fig.update_layout(title=f"{label} Price Chart", xaxis_title="Date", yaxis_title="Close")
                    st.plotly_chart(fig)
                else:
                    st.info(f"No data for {label} period.")
        # Prepare stock data for LLM
        stock_data_str = f"Symbol: {data['symbol']}\nName: {data['name']}\nPrice: {data['price']}\nP/E Ratio: {data['pe_ratio']}\n"
        for label, hist in data["history"].items():
            if hist:
                last = hist[-1]
                stock_data_str += f"{label} Close: {last['Close']} (as of {last['Date']})\n"
        # LLM analysis
        if llm:
            prompt = f"""
            Using the stock data below, provide:
            1. Short-term outlook
            2. Valuation insight (based on P/E)
            3. Risk factors
            4. Investor suitability
            Stock Data:
            {stock_data_str}
            """
            response = llm.invoke(prompt)
            llm_c.write(response.content)

    def act(self, query, context=None, llm=None):
        symbol = None
        if context and "symbol" in context:
            symbol = context["symbol"]
        else:
            symbol = self.identify_symbol(query)
        if not symbol:
            return "Please specify a valid stock symbol or company name."
        data = self.get_comprehensive_data(symbol)
        if "error" in data:
            return f"Error: {data['error']}"
        stock_data_str = f"Symbol: {data['symbol']}\nName: {data['name']}\nPrice: {data['price']}\nP/E Ratio: {data['pe_ratio']}\n"
        for label, hist in data["history"].items():
            if hist:
                last = hist[-1]
                stock_data_str += f"{label} Close: {last['Close']} (as of {last['Date']})\n"
        if llm is None:
            import openai
            import os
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
            llm = OpenAILLM()
        prompt = f"""
        Using the stock data below, provide:
        1. Short-term outlook
        2. Valuation insight (based on P/E)
        3. Risk factors
        4. Investor suitability
        Stock Data:
        {stock_data_str}
        """
        response = llm.invoke(prompt)
        return response.content

# Usage Example in Streamlit:
# import streamlit as st
# from market_analysis_agent import MarketAnalysisAgent
# agent = MarketAnalysisAgent()
# container = st.empty()
# agent.stream_stock_data("AAPL", container, llm=your_llm_instance)
