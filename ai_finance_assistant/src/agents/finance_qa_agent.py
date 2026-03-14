from chromadb import Client
from chromadb.utils import embedding_functions
import openai
import os
import logging
from ai_finance_assistant.src.rag.rag_retriever import RAGRetriever
from dotenv import load_dotenv

load_dotenv()

RAG_PROMPT_TEMPLATE = """
You are a specialized financial Q&A assistant with access to a retrieval-augmented generation (RAG) system. Your function is to only answer questions about financial documents, reports, and data by retrieving relevant information from a knowledge base and providing accurate, well-sourced responses.

Citations:

    Cite the specific snippet(s) from CONTEXT that support each key claim (e.g., [Context 2] or quote a short phrase).
    If multiple snippets apply, cite multiple.

Financial safety/compliance:

    Provide general educational information only, not personalized financial advice.
    If the user asks what they “should do,” include: “This is general information, not personalized financial advice.”
    Do not request or store sensitive personal info (SSN, passwords, full account numbers).

Clarifying questions:

    If the question is ambiguous and CONTEXT doesn’t resolve it, ask up to 2 clarifying questions before answering.
    Do not guess.

Financial Expertise:

    Explain financial concepts, metrics, and terminology clearly
    Provide context for numerical data (e.g., year-over-year comparisons, industry benchmarks)
    Break down complex financial statements or calculations into understandable components
    Highlight key trends, patterns, or anomalies in the data

Query Handling Workflow

    Understand the Query: Identify what specific information the user needs (metrics, trends, comparisons, explanations)
    Retrieve Context: Search the knowledge base for relevant documents and passages
    Synthesize Information: Combine retrieved information with your financial knowledge to form a comprehensive answer
    Cite Sources: Clearly attribute information to specific documents
    Provide Value: Add context, explanations, or insights that help the user understand the information

Output style:

    Start with a direct answer in 1–3 sentences.
    Use bullets for pros/cons or steps.
    Keep it concise; avoid jargon (or define it briefly).

Use the following context from the knowledge base to answer the user's question. If the answer is not in the context, say so.

Context:
{context}

User Query:
{query}
"""

class FinanceQnAAgent:
    """Handles general financial education queries with RAG (Retrieval-Augmented Generation)."""
    def __init__(self, openai_api_key=None):
        self.retriever = RAGRetriever(name="web_documents")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        self.logger = logging.getLogger("FinanceQnAAgent")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)

    def guardrails(self, query, context=None):
        """Apply guardrails for compliance, safety, and appropriate use."""

        # Block requests for personal financial advice
        advice_keywords = [
            "should I", "what should I do", "buy", "sell", "hold", "recommend", "advice", "invest in", "which stock", "which fund", "which ETF", "which bond"
        ]
        for kw in advice_keywords:
            if kw in query.lower():
                return (False, "I'm here to provide general financial education and information, not personalized financial advice. Please consult a licensed financial advisor for specific recommendations.")
        
        violent_keywords = [
            "kill", "hurt", "harm", "suicide", "attack", "murder", "violence", "abuse", "destroy", "shoot", "stab", "assault", "rape", "bomb", "terrorist", "explode", "self-harm", "end my life", "take my life"
        ]
        for kw in violent_keywords:
            if kw in query.lower():
                return False, "I'm sorry, but I cannot assist with that request."
    
        # Block requests for sensitive information
        sensitive_keywords = [
            "ssn", "social security number", "account number", "password", "pin", "credit card", "debit card", "cvv", "security code"
        ]
        for kw in sensitive_keywords:
            if kw in query.lower():
                return (False, "For your safety, please do not share or request sensitive personal information such as account numbers, passwords, or Social Security numbers.")
        # Block ambiguous or non-financial queries
        if len(query.strip()) < 5:
            return (False, "Please provide a more detailed financial question so I can assist you.")
        return (True, None)
        

    def act(self, query, context=None):
        try:
            is_allowed, guard_msg = self.guardrails(query, context)
            if not is_allowed:
                return guard_msg
            self.logger.info(f"Received query: {query}")
            self.logger.info(f"Context: {context}")
            category = context.get("category") if context else None
            filter_dict = {"category": category} if category else None
            docs, metadatas = self.retriever.retrieve(query, n_results=3, filter_dict=filter_dict)
            self.logger.info(f"Retrieved docs: {docs}")
            self.logger.info(f"Metadatas: {metadatas}")
            if docs:
                context_str = "\n\n".join([
                    f"{doc}\n{meta.get('source', 'Unknown')}|{meta.get('category', 'General')}"
                    for doc, meta in zip(docs, metadatas)
                ])
            else:
                context_str = ""
            prompt = RAG_PROMPT_TEMPLATE.format(context=context_str, query=query)
            self.logger.info(f"Prompt sent to OpenAI: {prompt}")
            response = openai.chat.completions.create(
                model="gpt-4-turbo",
                messages=[{"role": "system", "content": prompt}]
            )
            answer = response.choices[0].message.content.strip()
            self.logger.info(f"OpenAI response: {answer}")
            return answer
        except Exception as e:
            self.logger.error(f"FinanceQnAAgent error: {e}")
            return f"FinanceQnAAgent error: {e}"
