import requests
import openai
import os
import logging
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

class NewsSynthesizerAgent:
    """
    Synthesizes and summarizes financial news from multiple sources.
    Gathers news, filters duplicates/irrelevant info, and produces a unified summary using LLM for creative synthesis.
    """
    def __init__(self, sources: Optional[List[str]] = None, openai_api_key=None):
        newsapi_key = os.getenv("NEWSAPI_KEY")
        nytimes_key = os.getenv("NYTIMES_KEY")
        alphavantage_key = os.getenv("ALPHAVANTAGE_KEY")
        fmp_key = os.getenv("FMP_KEY")
        self.sources = sources or [
            f"https://newsapi.org/v2/top-headlines?category=business&apiKey={newsapi_key}",
            f"https://api.nytimes.com/svc/topstories/v2/business.json?api-key={nytimes_key}",
            f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&apikey={alphavantage_key}",
            f"https://financialmodelingprep.com/api/v3/stock_news?apikey={fmp_key}",
            # "https://www.wsj.com/news/business",  # 403 forbidden
            "https://www.cnbc.com/id/10001147/device/rss/rss.html",
            "https://www.reuters.com/business/finance/rss.xml",
            "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
            "https://www.bloomberg.com/feed/podcast/etf-report.xml",
            "https://www.investing.com/rss/news_25.rss",
            # Add more sources/APIs as needed
        ]
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        self.logger = logging.getLogger("NewsSynthesizerAgent")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)

    def fetch_news(self, query: str) -> List[str]:
        articles = []
        for url in self.sources:
            try:
                if url.endswith('.rss') or url.endswith('.xml'):
                    # Parse RSS/XML feeds
                    import feedparser
                    feed = feedparser.parse(url)
                    for entry in feed.entries:
                        title = entry.get('title', '')
                        summary = entry.get('summary', '')
                        if query.lower() in title.lower() or query.lower() in summary.lower():
                            articles.append(title + '. ' + summary)
                else:
                    resp = requests.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        # NewsAPI, NYTimes, AlphaVantage, FMP
                        if 'articles' in data:
                            for item in data.get('articles', []):
                                if query.lower() in item.get('title', '').lower() or query.lower() in item.get('description', '').lower():
                                    articles.append(item.get('title', '') + '. ' + item.get('description', ''))
                        elif 'results' in data:  # NYTimes
                            for item in data.get('results', []):
                                if query.lower() in item.get('title', '').lower() or query.lower() in item.get('abstract', '').lower():
                                    articles.append(item.get('title', '') + '. ' + item.get('abstract', ''))
                        elif 'feed' in data:  # Bloomberg podcast feed (if JSON)
                            for item in data.get('feed', []):
                                if query.lower() in item.get('title', '').lower() or query.lower() in item.get('summary', '').lower():
                                    articles.append(item.get('title', '') + '. ' + item.get('summary', ''))
                        # Add more parsing logic as needed
                    else:
                        self.logger.warning(f"Failed to fetch news from {url}: {resp.status_code}")
            except Exception as e:
                self.logger.error(f"Error fetching news from {url}: {e}")
        return articles

    def filter_and_summarize(self, articles: List[str]) -> str:
        unique_articles = list(set(articles))
        key_points = [a.split(". ")[0] for a in unique_articles if a]
        if not key_points:
            self.logger.warning("No relevant news found for the query.")
            return "No relevant news found for your query."
        prompt = f"""
        You are a financial news synthesizer. Given these key points from multiple sources, write a single, creative, and coherent summary that highlights the most important facts and trends. Do not simply list the points—combine them into a unified narrative with context.

        Key Points:
        {chr(10).join(key_points)}
        """
        try:
            response = openai.chat.completions.create(
                model="gpt-4-turbo",
                messages=[{"role": "system", "content": prompt}]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            self.logger.error(f"LLM synthesis error: {e}")
            return f"LLM synthesis error: {e}"

    def act(self, query, context=None):
        try:
            articles = self.fetch_news(query)
            return self.filter_and_summarize(articles)
        except Exception as e:
            self.logger.error(f"NewsSynthesizerAgent error: {e}")
            return f"NewsSynthesizerAgent error: {e}"
