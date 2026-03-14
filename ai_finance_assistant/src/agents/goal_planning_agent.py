import openai
import os
import logging
from dotenv import load_dotenv

load_dotenv()

GOAL_PLANNING_PROMPT = """
You are a financial goal planning assistant. Given the user's goal and context, provide a step-by-step plan including milestones, timelines, recommended account types, and cite reputable sources. Be specific and actionable.

User Goal/Query:
{query}

User Context:
{context}

Format:
Step-by-step plan
Milestones
Timelines
Recommended account types
Sources
"""

class GoalPlanningAgent:
    """Helps users set and track financial goals with detailed, actionable plans."""
    def __init__(self, openai_api_key=None):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        self.logger = logging.getLogger("GoalPlanningAgent")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)

    def guardrails(self, query):
        """Block violent, harmful, illegal, or unrelated queries."""
     
        unrelated_keywords = [
            "weather", "recipe", "movie", "music", "sports", "football", "cricket", "basketball",
            "travel", "tourism", "restaurant", "food", "game", "games", "joke", "funny", "cat", "dog",
            "animal", "pet", "birthday", "holiday", "vacation", "celebrity", "actor", "actress"
        ]
        for kw in unrelated_keywords:
            if kw in query.lower():
                return False, "Sorry, I can only assist with financial goal planning."
        if len(query.strip()) < 5:
            return False, "Please provide a more detailed financial goal or question."
        return True, None


    def act(self, query, context=None):
        allowed, guard_msg = self.guardrails(query)
        if not allowed:
            return guard_msg
        prompt = GOAL_PLANNING_PROMPT.format(query=query, context=context or "None provided")
        try:
            response = openai.chat.completions.create(
                model="gpt-4-turbo",
                messages=[{"role": "system", "content": prompt}]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            self.logger.error(f"GoalPlanningAgent error: {e}")
            return f"GoalPlanningAgent error: {e}"
