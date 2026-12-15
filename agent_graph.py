"""
agent_graph.py -- the LangGraph StateGraph tying everything together.

Flow:
  fetch (Claude decides to call fetch_url tool)
    -> classify (Claude reasons over content, picks one of 6 categories)
    -> [conditional routing] -> category-specific question generation
    -> collect_response (get the user's text answer)

Single agent, single tool (fetch_url). Categories only steer which prompt
template is used -- the actual questions are generated fresh from the real
page content every run.
"""

import re
from typing import TypedDict, List
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from fetch_tool import fetch_url as fetch_url_impl
from category_prompts import CATEGORY_PROMPTS

load_dotenv()

CATEGORIES = list(CATEGORY_PROMPTS.keys())  # e.g. ecommerce, blog_content, saas_product, ...


# --- State ---------------------------------------------------------------

class AgentState(TypedDict):
    url: str
    page_content: str
    fetch_failed: bool
    category: str
    questions: List[str]
    responses: List[dict]
    reaction: str


# --- Tool ------------------------------------------------------------------
# This is the ONLY real tool in the graph. classify/generate are reasoning
# steps (prompts), not tools -- they don't touch anything outside the model.

@tool
def fetch_url(url: str) -> str:
    """Fetch a webpage and return its title, meta description, headings,
    and visible body text. Use this to see what's actually on a page
    before classifying or commenting on it."""
    return fetch_url_impl(url)


model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
model_with_tools = model.bind_tools([fetch_url])


# --- Nodes -----------------------------------------------------------------

def fetch_node(state: AgentState) -> dict:
    """Claude decides to call fetch_url given the URL. Falls back to a
    direct call if the model doesn't invoke the tool for some reason,
    so the graph never stalls."""
    url = state["url"]
    messages = [
        SystemMessage(
            content=(
                "You are a web analysis assistant. You have a fetch_url tool "
                "that retrieves a page's content. Call it to see the page "
                "before doing anything else."
            )
        ),
        HumanMessage(content=f"Analyze this URL: {url}"),
    ]
    response = model_with_tools.invoke(messages)

    page_content = None
    for call in getattr(response, "tool_calls", []) or []:
        if call["name"] == "fetch_url":
            print(f"\n[Claude called tool: {call['name']}(url='{call['args'].get('url', url)}')]")
            page_content = fetch_url.invoke(call["args"])
            break

    if page_content is None:
        # Fallback: model didn't call the tool. Fetch directly so the
        # graph still has content to work with.
        print("\n[Claude did not call fetch_url -- falling back to a direct fetch]")
        page_content = fetch_url_impl(url)

    # fetch_url_impl returns "Error: ..." / "Warning: ..." strings on
    # failure instead of raising -- detect that explicitly here so a
    # dead fetch (404, timeout, bot-block, JS-only page) short-circuits
    # to a clear failure path instead of running classification and
    # question generation on unusable content.
    fetch_failed = page_content.strip().startswith(("Error:", "Warning:"))

    return {"page_content": page_content, "fetch_failed": fetch_failed}


def fetch_failed_node(state: AgentState) -> dict:
    """Terminal node for when the page couldn't be meaningfully fetched.
    Surfaces the real reason instead of guessing at feedback questions."""
    print("\n--- Could Not Analyze This Page ---")
    print(state["page_content"])
    print(
        "\nThis can happen with sites that block automated requests or "
        "render their content via JavaScript. Try a different URL, or a "
        "specific sub-page that's more likely to be publicly accessible."
    )
    return {"category": "unavailable", "questions": [state["page_content"]]}


def route_after_fetch(state: AgentState) -> str:
    return "fetch_failed" if state.get("fetch_failed") else "classify"


def classify_node(state: AgentState) -> dict:
    """Claude reasons over the fetched content and picks exactly one
    category from the closed set."""
    prompt = f"""Classify this webpage into exactly ONE of these categories:
{', '.join(CATEGORIES)}

Respond with ONLY the category key from the list above, nothing else.

Page content:
{state['page_content']}
"""
    response = model.invoke([HumanMessage(content=prompt)])
    category = response.content.strip().lower()

    if category not in CATEGORIES:
        category = "general"  # safety net if the model returns something unexpected

    return {"category": category}


def route_by_category(state: AgentState) -> str:
    """Conditional edge function -- just reads the category already
    decided in classify_node and routes accordingly."""
    return state["category"]


def parse_numbered_questions(raw_text: str) -> List[str]:
    """Splits Claude's numbered-list output into individual question strings.
    Handles the '1. question text' format requested in BASE_INSTRUCTIONS.
    Falls back to treating the whole response as one item if no numbered
    lines are found, so nothing is silently dropped."""
    lines = raw_text.strip().splitlines()
    questions = []
    current = ""
    for line in lines:
        match = re.match(r"^\s*\d+[\.\)]\s+(.*)", line)
        if match:
            if current:
                questions.append(current.strip())
            current = match.group(1)
        elif line.strip():
            # continuation of the previous question (wrapped line)
            current += " " + line.strip()
    if current:
        questions.append(current.strip())
    return questions if questions else [raw_text.strip()]


def make_question_node(category: str):
    """Returns a node function for a given category, using that
    category's prompt template from category_prompts.py."""

    def node(state: AgentState) -> dict:
        template = CATEGORY_PROMPTS[category]
        prompt = template.format(page_content=state["page_content"])
        response = model.invoke([HumanMessage(content=prompt)])
        questions = parse_numbered_questions(response.content)
        return {"questions": questions}

    return node


def collect_response_node(state: AgentState) -> dict:
    """Asks each generated question one at a time, so answers can be
    given -- and later reviewed -- per question rather than as one
    combined block of text."""
    print("\n--- Feedback Questions ---")
    responses = []
    for i, question in enumerate(state["questions"], start=1):
        print(f"\n{i}. {question}")
        answer = input("Your answer: ")
        responses.append({"question": question, "answer": answer})
    return {"responses": responses}


def react_to_responses_node(state: AgentState) -> dict:
    """Claude reacts to the person's actual answers. This is a plain
    reasoning step, not a tool call -- no tool is needed to respond to
    text that's already in hand, so this skips the tool-calling model
    and just uses a direct invoke()."""
    qa_pairs = "\n".join(
        f"Q: {r['question']}\nA: {r['answer']}" for r in state["responses"]
    )
    prompt = f"""You asked the owner of this website ({state['url']}) some feedback
questions, and they responded. Here are the question/answer pairs:

{qa_pairs}

Write a short, natural 2-4 sentence reaction to their answers. Reference
their actual points specifically -- don't give a generic acknowledgment.
If any answer reveals something worth a brief, genuine follow-up thought
or gentle pushback, include it. Keep the tone conversational, not formal."""

    response = model.invoke([HumanMessage(content=prompt)])
    return {"reaction": response.content.strip()}


# --- Graph assembly ---------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("fetch", fetch_node)
    graph.add_node("fetch_failed", fetch_failed_node)
    graph.add_node("classify", classify_node)
    for cat in CATEGORIES:
        graph.add_node(cat, make_question_node(cat))
    graph.add_node("collect_response", collect_response_node)
    graph.add_node("react_to_responses", react_to_responses_node)

    graph.set_entry_point("fetch")
    graph.add_conditional_edges(
        "fetch",
        route_after_fetch,
        {"fetch_failed": "fetch_failed", "classify": "classify"},
    )
    graph.add_edge("fetch_failed", END)  # dead end -- no point collecting a response
    graph.add_conditional_edges(
        "classify",
        route_by_category,
        {cat: cat for cat in CATEGORIES},  # category string -> node name
    )
    for cat in CATEGORIES:
        graph.add_edge(cat, "collect_response")
    graph.add_edge("collect_response", "react_to_responses")
    graph.add_edge("react_to_responses", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    url = input("Enter a URL to analyze: ").strip()
    final_state = app.invoke({"url": url})
    if final_state.get("category") == "unavailable":
        print("\nDone. Page could not be analyzed.")
    else:
        print(f"\nDone. Category: {final_state['category']}")
        print("\n--- Summary of Your Responses ---")
        for i, r in enumerate(final_state["responses"], start=1):
            print(f"\n{i}. {r['question']}")
            print(f"   Answer: {r['answer']}")
        print("\n--- Claude's Reaction ---")
        print(final_state["reaction"])
