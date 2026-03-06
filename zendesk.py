import requests
from bs4 import BeautifulSoup
from config import ZENDESK_SUBDOMAIN, ZENDESK_EMAIL, ZENDESK_API_TOKEN


def search_articles(query: str, limit: int = 3) -> list[dict]:
    """Search Zendesk Help Center articles using authenticated API."""
    url = f"https://{ZENDESK_SUBDOMAIN}.zendesk.com/api/v2/help_center/articles/search.json"

    response = requests.get(
        url,
        auth=(f"{ZENDESK_EMAIL}/token", ZENDESK_API_TOKEN),
        params={"query": query, "per_page": limit}
    )
    response.raise_for_status()

    articles = []
    for result in response.json().get("results", []):
        soup = BeautifulSoup(result.get("body", ""), "html.parser")
        articles.append({
            "title": result["title"],
            "content": soup.get_text(separator="\n", strip=True)[:2000],
            "url": result["html_url"],
        })
    return articles
