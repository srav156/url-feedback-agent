# URL Feedback Agent (LangGraph)

Give it a URL. The agent fetches the page, classifies the site, asks you category-specific questions about it, and reacts to your answers.

## How it works

1. **fetch**: Claude calls the `fetch_url` tool to read the page (title, description, headings, body text). If the page can't be fetched, the graph ends gracefully.
2. **classify**: Claude picks one of the site categories defined in `category_prompts.py`.
3. **question generation**: the graph routes to a category-specific node that writes questions from the real page content.
4. **collect_response**: you answer each question in the terminal.
5. **react_to_responses**: Claude summarizes and reacts to your answers.

Built with LangGraph (`StateGraph`, conditional routing), LangChain (`ChatAnthropic`), `requests` and BeautifulSoup. Playwright is an optional fallback for JavaScript-rendered pages.

## Files

| File | Purpose |
|---|---|
| `agent_graph.py` | The graph and entry point |
| `fetch_tool.py` | The `fetch_url` tool (requests, with optional Playwright fallback) |
| `category_prompts.py` | Prompt templates per site category |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# optional, for JavaScript-heavy sites:
playwright install chromium
```

Copy `.env.example` to `.env` and add your key:

```
ANTHROPIC_API_KEY=your_key_here
```

## Run

```bash
source venv/bin/activate
python3 agent_graph.py
```

To test just the fetch tool: `python3 fetch_tool.py`

Do not share or commit `.env`.
