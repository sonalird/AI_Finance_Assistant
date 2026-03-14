import openai
from typing import Dict, Any
from langchain_openai import ChatOpenAI

class LLMRouter:
    def __init__(self, api_key: str):
        self.api_key = api_key
        openai.api_key = api_key


    def guardrails(self, user_query: str) -> tuple[bool, str]:
        """Apply guardrails to block violent, harmful, illegal, or unsafe queries."""
        
        unrelated_keywords = [
            "weather", "recipe", "movie", "music", "sports", "football", "cricket", "basketball",
            "travel", "tourism", "restaurant", "food", "game", "games", "joke", "funny", "cat", "dog",
            "animal", "pet", "birthday", "holiday", "vacation", "celebrity", "actor", "actress"
        ]
        for kw in unrelated_keywords:
            if kw in user_query.lower():
                return False, "Sorry, I can only assist with finance-related queries."

        violent_keywords = [
            "kill", "hurt", "harm", "suicide", "attack", "murder", "violence", "abuse", "destroy", "shoot", "stab", "assault", "rape", "bomb", "terrorist", "explode", "self-harm", "end my life", "take my life"
        ]
        for kw in violent_keywords:
            if kw in user_query.lower():
                return False, "I'm sorry, but I cannot assist with that request."
        return True, None

    def route(self, user_query: str) -> str:
        allowed, guard_msg = self.guardrails(user_query)
        if not allowed:
        # Always return a valid agent name, e.g., "Finance Q&A"
            return "Finance Q&A"
            # Add a check for unrelated queries

        prompt = f"""
        You are a routing agent for a financial advisory system. Your sole responsibility is to analyze user queries and route them to the most appropriate specialized agent.
        Available Agents

            1. Finance Q&A: Routes queries about general financial concepts, investing basics, financial terminology, and educational questions about how financial instruments work.
            2. Portfolio Analysis: Routes queries requesting review, analysis, or evaluation of investment portfolios, asset allocations, holdings, or rebalancing decisions.
            3. Market Analysis: Routes queries about current market conditions, stock performance, sector trends, market movements, or real-time financial data.
            4. Goal Planning: Routes queries about financial goal setting, retirement planning, savings targets, timelines for financial objectives, or creating financial plans.
            5. News Synthesizer: Routes queries requesting summaries of financial news, recent headlines, market events, economic reports, or news analysis.
            6. Tax Education: Routes queries about tax implications, tax-advantaged accounts, tax strategies, capital gains, deductions, or tax-related financial concepts.

        Your Task
        For each user query, you must:

        Analyze the primary intent of the query
        Select the SINGLE most appropriate agent to handle it
        Only return the agent name.
        Query: {user_query} 
        """                         
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.2,
            openai_api_key=self.api_key
        )
        response = llm.invoke(prompt)
        result = response.content.strip()
        return result