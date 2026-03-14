import openai
import os
import logging
from dotenv import load_dotenv
from ai_finance_assistant.src.rag.rag_retriever import RAGRetriever

load_dotenv()

TAX_RAG_PROMPT_TEMPLATE = """
You are a tax education assistant. Use the following context from the knowledge base to answer the user's question about tax concepts. 
Always explain in simple, educational language. Use phrases like "generally", "typically", and "for educational purposes". 
Include a disclaimer that you do not provide personalized tax advice or calculate exact tax liability.

Context:
{context}

User Query:
{query}

Answer for educational purposes only, as clearly and concisely as possible.
"""

class TaxEducationAgent:
    """Educates users about tax topics and strategies using RAG and LLM synthesis."""
    def __init__(self, openai_api_key=None):
        self.retriever = RAGRetriever(name="tax_education")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        self.logger = logging.getLogger("TaxEducationAgent")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)

    def act(self, query, context=None):
        try:
            docs, metadatas = self.retriever.retrieve(query, n_results=3)
            context_str = ""
            if docs:
                context_str = "\n\n".join([
                    f"{doc}\nSource: {meta.get('source', 'Unknown')}" for doc, meta in zip(docs, metadatas)
                ])
            prompt = TAX_RAG_PROMPT_TEMPLATE.format(context=context_str, query=query)
            response = openai.chat.completions.create(
                model="gpt-4-turbo",
                messages=[{"role": "system", "content": prompt}]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            self.logger.error(f"TaxEducationAgent error: {e}")
            return f"TaxEducationAgent error: {e}"
