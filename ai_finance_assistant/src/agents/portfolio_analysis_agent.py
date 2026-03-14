import openai
import os
import csv
import logging
from dotenv import load_dotenv

load_dotenv()


class PortfolioAnalysisAgent:
    """
    Analyzes user's investment portfolio and provides insights on performance, risk, diversification, suitability, and recommendations using LLM.
    Accepts portfolio as a dict or as a CSV file path in context['portfolio_csv'].
    """
    def __init__(self, openai_api_key=None):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        self.logger = logging.getLogger("PortfolioAnalysisAgent")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)

    def read_portfolio_csv(self, csv_path):
        portfolio = {}
        try:
            with open(csv_path, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    asset = row.get('Asset') or row.get('Type') or row.get('Name')
                    value = row.get('Value') or row.get('Amount') or row.get('Current Value')
                    if asset and value:
                        try:
                            portfolio[asset] = float(value.replace(',', ''))
                        except Exception as e:
                            self.logger.warning(f"Invalid value for {asset}: {value} ({e})")
                            continue
        except Exception as e:
            self.logger.error(f"Error reading CSV: {e}")
            return {}, f"Error reading CSV: {e}"
        return portfolio, None

    def act(self, query, context=None):
        context = context or {}
        portfolio = None
        csv_error = None
        try:
            if 'portfolio_csv' in context:
                portfolio, csv_error = self.read_portfolio_csv(context['portfolio_csv'])
            #if not portfolio:
            #   portfolio = context.get("portfolio", {
            #       "Stocks": 50000,
            #       "Bonds": 20000,
            #       "Real Estate": 15000,
            #       "Cash": 5000
            #   })
            user_goals = context.get("goals", "long-term growth")
            time_horizon = context.get("time_horizon", "5+ years")
            risk_tolerance = context.get("risk_tolerance", "moderate")
            prompt = f"""
            You are a portfolio analysis assistant. Given the user's portfolio and context, analyze the following step by step:
            1. Portfolio breakdown (asset types, allocation, sectors, geographies)
            2. Performance (returns, gains/losses, benchmark comparison)
            3. Risk (volatility, concentration, drawdown)
            4. Diversification (asset class, sector, geography, market cap)
            5. Suitability (alignment with user goals, time horizon, risk tolerance)
            6. Inefficiencies (overlap, expenses, tax, underperformance)
            7. Recommendations (rebalancing, allocation, risk, tax)
            Use the latest market trends and explain what’s working and what can be improved. Be concise, actionable, and cite trends if possible.

            Portfolio: {portfolio}
            User Goals: {user_goals}
            Time Horizon: {time_horizon}
            Risk Tolerance: {risk_tolerance}
            User Query: {query}
            """
            if csv_error:
                prompt = f"Warning: {csv_error}\n" + prompt
            response = openai.chat.completions.create(
                model="gpt-4-turbo",
                messages=[{"role": "system", "content": prompt}]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            self.logger.error(f"PortfolioAnalysisAgent error: {e}")
            return f"PortfolioAnalysisAgent error: {e}"
