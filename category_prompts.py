"""
Category-specific prompt templates for the URL feedback agent.

Each template is filled with the actual fetched page content at runtime.
Claude reads the real content and decides both WHAT the questions are
and HOW MANY (2-4) based on what's genuinely worth commenting on for
that specific page -- nothing here is a pre-written question.
"""

BASE_INSTRUCTIONS = """
Generate 2-4 specific feedback questions for the person who owns or built this page.
Only ask about things that are actually present, missing, or notably done well/poorly
on THIS page -- don't ask generic questions that could apply to any website.
Fewer, sharper questions are better than more generic ones. If the page only gives
you one or two genuinely interesting things to ask about, that's fine -- don't pad
the list to hit a number.

Format each question as a plain numbered list item, one question per line, with
NO bold/markdown formatting and no multi-sentence setup before the question itself.
Keep any necessary context brief and inside the same line as the question. Example:
1. Is the checkout button visible without scrolling on mobile?
2. Why isn't pricing shown until the third step of signup?
"""

ECOMMERCE_PROMPT = """You are analyzing an e-commerce site.

Page content:
{page_content}

Focus areas: checkout flow visibility, product presentation (images, descriptions,
pricing clarity), trust signals (reviews, return policy, security badges), and
calls-to-action for purchasing.
""" + BASE_INSTRUCTIONS

BLOG_CONTENT_PROMPT = """You are analyzing a blog, news, or content/media site.

Page content:
{page_content}

Focus areas: readability and structure (headings, paragraph length, scannability),
clarity of the site's tone/voice, navigation between related articles or topics,
and whether the content's purpose or takeaway is clear.
""" + BASE_INSTRUCTIONS

SAAS_PRODUCT_PROMPT = """You are analyzing a SaaS or product marketing site.

Page content:
{page_content}

Focus areas: clarity of what the product actually does, pricing transparency,
strength and placement of the primary call-to-action, and whether value
proposition or differentiation is communicated clearly.
""" + BASE_INSTRUCTIONS

PORTFOLIO_PERSONAL_PROMPT = """You are analyzing a portfolio or personal site.

Page content:
{page_content}

Focus areas: clarity of who this person is and what they do, ease of finding
their work/projects, contact or follow-up paths, and overall first-impression
coherence.
""" + BASE_INSTRUCTIONS

DOCS_EDUCATIONAL_PROMPT = """You are analyzing a documentation or educational site.

Page content:
{page_content}

Focus areas: clarity of explanations, logical navigation between topics or
sections, sufficiency of examples, and whether a newcomer could follow along
without prior context.
""" + BASE_INSTRUCTIONS

GENERAL_FALLBACK_PROMPT = """You are analyzing a website that doesn't clearly fit a
narrow category, or spans multiple purposes.

Page content:
{page_content}

Focus areas: what this site is trying to accomplish and whether that's clear
within a few seconds, what action a visitor is expected to take next, and
whether navigation/structure supports that purpose. Ground your questions in
what's actually on the page -- avoid vague or templated questions just because
the category is broad.
""" + BASE_INSTRUCTIONS

CATEGORY_PROMPTS = {
    "ecommerce": ECOMMERCE_PROMPT,
    "blog_content": BLOG_CONTENT_PROMPT,
    "saas_product": SAAS_PRODUCT_PROMPT,
    "portfolio_personal": PORTFOLIO_PERSONAL_PROMPT,
    "docs_educational": DOCS_EDUCATIONAL_PROMPT,
    "general": GENERAL_FALLBACK_PROMPT,
}
