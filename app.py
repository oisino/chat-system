import json
import uuid
import os
from flask import Flask, render_template, request, Response
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langfuse import Langfuse, observe
from zendesk import search_articles
from config import (
    ANTHROPIC_API_KEY,
    LANGFUSE_PUBLIC_KEY,
    LANGFUSE_SECRET_KEY,
    LANGFUSE_HOST,
)

# Set LangFuse environment variables
os.environ["LANGFUSE_PUBLIC_KEY"] = LANGFUSE_PUBLIC_KEY or ""
os.environ["LANGFUSE_SECRET_KEY"] = LANGFUSE_SECRET_KEY or ""
os.environ["LANGFUSE_HOST"] = LANGFUSE_HOST or "https://cloud.langfuse.com"

app = Flask(__name__)

# =============================================================================
# LANGFUSE CLIENT
# =============================================================================
langfuse = Langfuse()

# =============================================================================
# INTENT CONFIGURATION (easy to extend - just add new intents here)
# =============================================================================
INTENTS = {
    "refund": {
        "description": "User wants a refund or is asking about charges/money back",
        "handler": "canned",
        "response": """I understand you're asking about a refund. Unfortunately, I can't process refunds through this chat.

Please contact our support team directly for refund requests:
- Email: support@recharge.com
- Or visit your account dashboard

They'll be able to verify your account and assist with your refund request."""
    },
    "shipping": {
        "description": "User asking about shipping, delivery, or tracking",
        "handler": "search",
        "prompt": "You are a Recharge support assistant helping with shipping questions. Search documentation for shipping-related info. Be helpful and concise."
    },
    "general": {
        "description": "Any other question about Recharge",
        "handler": "search",
        "prompt": "You are a helpful Recharge support assistant. Search documentation to answer the user's question. Be concise and cite sources."
    }
}

# =============================================================================
# LLM SETUP
# =============================================================================
llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    api_key=ANTHROPIC_API_KEY,
)


# =============================================================================
# INTENT CLASSIFIER
# =============================================================================
@observe(name="classify_intent")
def classify_intent(message: str) -> str:
    """Use Claude to classify the user's intent."""
    intent_descriptions = "\n".join([
        f"- {name}: {config['description']}"
        for name, config in INTENTS.items()
    ])

    classifier_prompt = f"""Classify this user message into ONE of these intents:
{intent_descriptions}

User message: "{message}"

Respond with ONLY the intent name (e.g., "refund" or "general"). Nothing else."""

    response = llm.invoke([HumanMessage(content=classifier_prompt)])
    intent = response.content.strip().lower()

    # Fallback to general if unknown
    return intent if intent in INTENTS else "general"


# =============================================================================
# ZENDESK SEARCH TOOL
# =============================================================================
@tool
def search_support_docs(query: str) -> str:
    """Search Recharge support documentation."""
    articles = search_articles(query)
    if not articles:
        return "No relevant documentation found."

    results = []
    for a in articles:
        results.append(f"**{a['title']}**\n{a['url']}\n\n{a['content']}")
    return "\n\n---\n\n".join(results)


# =============================================================================
# INTENT HANDLERS
# =============================================================================
def handle_canned_response(config: dict) -> str:
    """Return a fixed response."""
    return config["response"]


def extract_text_content(content) -> str:
    """Extract text from LangChain message content (handles str or list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Content is a list of blocks - extract text blocks only
        text_parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif isinstance(block, str):
                text_parts.append(block)
        return "\n".join(text_parts)
    return str(content) if content else ""


@observe(name="search_and_respond")
def handle_search_response(message: str, config: dict) -> str:
    """Search docs and generate response using intent-specific prompt."""
    system_prompt = config.get("prompt", "You are a helpful assistant.")

    llm_with_tools = llm.bind_tools([search_support_docs])

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=message)
    ]

    # Loop until we get a response without tool calls (max 5 iterations)
    for _ in range(5):
        response = llm_with_tools.invoke(messages)

        if not response.tool_calls:
            # No more tool calls - return the text response
            return extract_text_content(response.content)

        # Process tool calls
        messages.append(response)

        for tool_call in response.tool_calls:
            if tool_call["name"] == "search_support_docs":
                tool_result = search_support_docs.invoke(tool_call["args"])
                messages.append(ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call["id"]
                ))

    # If we hit max iterations, return whatever content we have
    return extract_text_content(response.content) or "I couldn't complete the search. Please try again."


@observe(name="handle_intent")
def handle_intent(intent: str, message: str) -> str:
    """Route to the appropriate handler based on intent."""
    config = INTENTS[intent]

    if config["handler"] == "canned":
        return handle_canned_response(config)
    elif config["handler"] == "search":
        return handle_search_response(message, config)
    else:
        return "Sorry, I couldn't process your request."


# =============================================================================
# ROUTES
# =============================================================================
@app.route("/")
def index():
    return render_template("index.html")


@observe(name="chat_request")
def process_chat(message: str, session_id: str) -> str:
    """Process a chat message with LangFuse tracing."""
    # Step 1: Classify intent
    intent = classify_intent(message)

    # Step 2: Handle based on intent
    response = handle_intent(intent, message)

    return response


@app.route("/chat", methods=["POST"])
def chat():
    message = request.json.get("message", "")
    session_id = request.json.get("session_id", str(uuid.uuid4()))

    def generate():
        response = process_chat(message, session_id)
        yield f"data: {json.dumps(response)}\n\n"
        yield "data: [DONE]\n\n"

        # Flush traces
        langfuse.flush()

    return Response(generate(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(debug=True, port=5001)
