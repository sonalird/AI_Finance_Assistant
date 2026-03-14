# Orchestrator for Multi-Agent Workflow using LangGraph
from langgraph.graph import StateGraph, START
from ai_finance_assistant.src.agents.finance_qa_agent import FinanceQnAAgent
from ai_finance_assistant.src.agents.portfolio_analysis_agent import PortfolioAnalysisAgent
from ai_finance_assistant.src.agents.market_analysis_agent import MarketAnalysisAgent
from ai_finance_assistant.src.agents.goal_planning_agent import GoalPlanningAgent
from ai_finance_assistant.src.agents.news_synthesizer_agent import NewsSynthesizerAgent
from ai_finance_assistant.src.agents.tax_education_agent import TaxEducationAgent
from ai_finance_assistant.src.core.llm_router import LLMRouter
from ai_finance_assistant.src.utils.chromadb_loader import test_ingestion
from ai_finance_assistant.src.utils.redis_session import save_session, load_session
import yaml
import os
from dotenv import load_dotenv
from typing import TypedDict, Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Orchestrator")

# Load environment variables from .env file
load_dotenv()

class AgentState(TypedDict):
    query: str
    context: dict
    result: Optional[str]
    agent: str

def router_node(state, router) -> AgentState:
    #test_ingestion()
    logger.info(f"Routing query: {state.get('query')}")
    agent_name = router.llm_router.route(state["query"])
    allowed, guard_msg = router.llm_router.guardrails(state["query"])
    if not allowed:
        state["result"] = guard_msg or "Sorry, your query cannot be processed due to safety or policy reasons."
    logger.info(f"Routed to agent: {agent_name}")
    state["agent"] = agent_name
    return {"state": state, "agent": agent_name}

def agent_node(state, agent) -> AgentState:
    logger.info(f"Agent node called with state: {state}")
    # Ensure state is always a dict with 'query'
    if isinstance(state, dict) and "query" in state:
        s = state
    elif isinstance(state, dict) and "state" in state and "query" in state["state"]:
        s = state["state"]
    elif isinstance(state, tuple) and hasattr(state[0], 'get') and "query" in state[0]:
        s = state[0]
    else:
        raise ValueError("State passed to agent_node does not contain 'query'. State: {}".format(state))
    # Load session if session_id exists
    session_id = s.get("session_id")
    if session_id:
        logger.info(f"Loading session: {session_id}")
        loaded_state = load_session(session_id)
        if loaded_state:
            s.update(loaded_state)
    if "result" in s and s["result"]:
        return {"result": s["result"], "agent": s.get("agent", "")}
    result = agent.act(s["query"], s.get("context", {}))
    logger.info(f"Agent result: {result}")
    s["result"] = result
    # Save session after agent acts
    if session_id:
        logger.info(f"Saving session: {session_id}")
        save_session(session_id, s)
    return s

def response_node(state):
    logger.info(f"Response node returning state: {state}")
    return state

class WorkflowRouter:
    def __init__(self):
        self.finance_qa = FinanceQnAAgent()
        self.portfolio_analysis = PortfolioAnalysisAgent()
        self.market_analysis = MarketAnalysisAgent()
        self.goal_planning = GoalPlanningAgent()
        self.news_synthesizer = NewsSynthesizerAgent()
        self.tax_education = TaxEducationAgent()
        self.llm_router = LLMRouter(api_key=os.getenv("OPENAI_API_KEY"))

class FinanceWorkflow:
    def __init__(self, router: WorkflowRouter):
        self.router = router
        self.graph = StateGraph(AgentState)  # Use AgentState for shared state
        # Add nodes
        self.graph.add_node("router", lambda state: router_node(state, router))
        self.graph.add_node("Finance Q&A", lambda state: agent_node(state, router.finance_qa))
        self.graph.add_node("Portfolio Analysis", lambda state: agent_node(state, router.portfolio_analysis))
        self.graph.add_node("Market Analysis", lambda state: agent_node(state, router.market_analysis))
        self.graph.add_node("Goal Planning", lambda state: agent_node(state, router.goal_planning))
        self.graph.add_node("News Synthesizer", lambda state: agent_node(state, router.news_synthesizer))
        self.graph.add_node("Tax Education", lambda state: agent_node(state, router.tax_education))
        self.graph.add_node("response", response_node)
        # Add edges
        self.graph.add_edge("__start__", "router")
        self.graph.add_conditional_edges(
            "router",

            lambda state: state.get("agent", "Finance Q&A"),
            {
                "Finance Q&A": "Finance Q&A",
                "Portfolio Analysis": "Portfolio Analysis",
                "Market Analysis": "Market Analysis",
                "Goal Planning": "Goal Planning",
                "News Synthesizer": "News Synthesizer",
                "Tax Education": "Tax Education"
            }
        )
        self.graph.add_edge("Finance Q&A", "response")
        self.graph.add_edge("Portfolio Analysis", "response")
        self.graph.add_edge("Market Analysis", "response")
        self.graph.add_edge("Goal Planning", "response")
        self.graph.add_edge("News Synthesizer", "response")
        self.graph.add_edge("Tax Education", "response")
        self.app = self.graph.compile()
        self.conversation_history = []  # Store multi-turn conversation

    def run(self, user_query, context=None, session_id=None):
        logger.info(f"Workflow run called with query: {user_query}, session_id: {session_id}")
        if not user_query or not str(user_query).strip():
            logger.warning("Empty query submitted to workflow.")
            return {"result": "Please enter a question or prompt before submitting.", "agent": None}
        if context is None:
            context = {}
        # Multi-turn: pass conversation history in context
        context["conversation_history"] = self.conversation_history
        state: AgentState = {"query": user_query, "context": context}
        result = self.app.invoke(state)
        logger.info(f"Workflow result: {result}")
        # Save turn in conversation history
        self.conversation_history.append({
            "query": user_query,
            "agent": result.get("agent"),
            "result": result.get("result")
        })
        if session_id:
            save_session(session_id, result)
        return result

    def clear_history(self, session_id=None):
        """Clear the conversational history for a session by resetting messages to an empty list."""
        self.conversation_history = []
        if not session_id:
            return False
        state = load_session(session_id)
        if state:
            state["messages"] = []
            save_session(session_id, state)
            return True
        return False


