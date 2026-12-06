"""
CrewAI Multi-Agent API
Single-file deployment edition: all 10 workflow implementations are embedded
in this file so the submission repository only needs app.py, requirements.txt,
and README.md.
"""

import csv
import inspect
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType

from dotenv import load_dotenv
from crewai import LLM
from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
)
from starlette.concurrency import run_in_threadpool


# Load a local .env only when one exists. It is intentionally not included
# in the three-file submission; configure GEMINI_API_KEY in the environment.
load_dotenv()

APP_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(
    os.getenv(
        "CREWAI_OUTPUT_DIR",
        str(Path(tempfile.gettempdir()) / "crewai_outputs"),
    )
).expanduser()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Workflow source files originally used PROJECT_ROOT for generated artifacts.
# Keep that name as an alias, but store outputs outside the submission folder.
PROJECT_ROOT = OUTPUT_DIR

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Set it as an environment variable "
        "before starting the application."
    )

llm = LLM(
    model="gemini/gemini-3.1-flash-lite-preview",
    api_key=API_KEY,
    temperature=0.3,
    max_tokens=1500,
)


def _load_embedded_workflow(name: str, source: str) -> ModuleType:
    """Load one workflow in its own module namespace to avoid name collisions."""
    module_name = f"_embedded_workflow_{name}"
    module = ModuleType(module_name)
    module.__file__ = f"<embedded:{name}>"
    module.PROJECT_ROOT = PROJECT_ROOT
    module.llm = llm
    sys.modules[module_name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


WORKFLOW_SOURCES = {
    'blog': r'''import logging

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS


logger = logging.getLogger(__name__)


@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo and return titles, links, and summaries."""
    try:
        results = DDGS().text(query, max_results=5)
        output = []

        for result in results:
            output.append(
                f"Title: {result.get('title', '')}\n"
                f"Link: {result.get('href', '')}\n"
                f"Summary: {result.get('body', '')}"
            )

        return "\n\n".join(output) if output else "No results found."

    except Exception:
        logger.exception("DuckDuckGo search failed")
        return "Search failed. Do not invent search results."


researcher = Agent(
    role="Blog Researcher",
    goal="Find useful and relevant information about the given topic",
    backstory=(
        "You are a careful researcher who gathers relevant facts, "
        "examples, benefits, challenges, and source URLs."
    ),
    tools=[duckduckgo_search],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

writer = Agent(
    role="Blog Writer",
    goal="Write an engaging blog post of approximately 600 words",
    backstory=(
        "You are a professional writer who turns research notes "
        "into clear, informative, well-structured blog posts."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

editor = Agent(
    role="Blog Editor",
    goal="Improve the blog post's clarity, grammar, and consistency",
    backstory=(
        "You are a meticulous editor who improves writing, "
        "removes repetition, and checks claims against supplied research."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

research_task = Task(
    description=(
        "Research the topic: {topic}. Use DuckDuckGo to find relevant "
        "information. Collect important facts, examples, benefits, "
        "challenges, and source URLs. Do not invent sources or statistics."
    ),
    expected_output=(
        "Structured research notes containing key findings, "
        "examples, challenges, and source URLs."
    ),
    agent=researcher,
)

writing_task = Task(
    description=(
        "Write an approximately 600-word blog post about {topic} "
        "using the research notes. Include a title, introduction, "
        "headings, examples, and conclusion. Preserve relevant source "
        "URLs and do not invent facts or citations."
    ),
    expected_output="A complete Markdown blog post of approximately 600 words.",
    agent=writer,
    context=[research_task],
)

editing_task = Task(
    description=(
        "Edit the blog post about {topic}. Improve grammar, clarity, "
        "structure, and tone. Remove repetition and compare factual "
        "claims with the research notes. Preserve relevant source URLs. "
        "Return only the final Markdown blog post."
    ),
    expected_output="A polished final Markdown blog post.",
    agent=editor,
    context=[research_task, writing_task],
)

blog_crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task],
    process=Process.sequential,
    verbose=True,
)


async def run_blog(topic: str) -> str:
    result = await blog_crew.kickoff_async(inputs={"topic": topic})
    return result.raw
''',
    'competitor': r'''import logging

import requests
from bs4 import BeautifulSoup
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS


logger = logging.getLogger(__name__)


@tool("Website Scraper")
def scrape_website(url: str) -> str:
    """Extract readable text from a publicly accessible website."""
    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "CompetitorResearchBot/1.0"},
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup(
            ["script", "style", "nav", "footer", "header", "noscript"]
        ):
            element.decompose()

        text = " ".join(soup.stripped_strings)
        return text[:12000] if text else "No readable text found."

    except requests.RequestException as error:
        logger.warning("Website scraping failed for %s: %s", url, error)
        return f"Unable to retrieve website: {url}. Error: {type(error).__name__}"


@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo and return titles, links, and summaries."""
    try:
        results = DDGS().text(query, max_results=5)
        output = []

        for result in results:
            output.append(
                f"Title: {result.get('title', '')}\n"
                f"Link: {result.get('href', '')}\n"
                f"Summary: {result.get('body', '')}"
            )

        return "\n\n".join(output) if output else "No results found."

    except Exception:
        logger.exception("DuckDuckGo search failed")
        return "Search failed. Do not invent search results."


site_scraper = Agent(
    role="Competitor Website Researcher",
    goal="Extract useful product and company information from competitor websites",
    backstory=(
        "You analyze publicly accessible company websites and identify "
        "products, features, target customers, and positioning. "
        "You distinguish observed facts from missing information."
    ),
    tools=[scrape_website],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

pricing_analyst = Agent(
    role="Competitor Pricing Analyst",
    goal="Compare competitor plans, prices, and pricing models",
    backstory=(
        "You carefully examine pricing evidence and compare subscription "
        "tiers, included features, billing terms, and missing information. "
        "You never invent prices."
    ),
    tools=[scrape_website],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

news_analyst = Agent(
    role="Competitor News Analyst",
    goal="Find relevant competitor announcements and recent developments",
    backstory=(
        "You investigate publicly available news and announcements. "
        "You provide source URLs and distinguish verified information "
        "from unverified claims."
    ),
    tools=[duckduckgo_search],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

manager_agent = Agent(
    role="Competitor Intelligence Manager",
    goal=(
        "Coordinate the research team, delegate tasks to the appropriate "
        "analysts, review their findings, and ensure the final report "
        "is evidence-based and complete."
    ),
    backstory=(
        "You are an experienced competitive intelligence manager. "
        "You coordinate website research, pricing analysis, and news "
        "research, resolve gaps where possible, and oversee the final SWOT report."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=True,
    max_iter=8,
    memory=False,
)

strategist = Agent(
    role="Competitive Strategy Analyst",
    goal="Produce a clear, evidence-based SWOT analysis of three competitors",
    backstory=(
        "You are a strategic analyst who synthesizes product, pricing, "
        "and news evidence into Strengths, Weaknesses, Opportunities, "
        "and Threats. You identify evidence gaps and avoid unsupported claims."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
    memory=False,
)

site_research_task = Task(
    description=(
        "Research these three competitor websites: {competitors}. "
        "Use the Website Scraper tool on each URL. Identify company "
        "positioning, products, features, target customers, and "
        "differentiators. Include source URLs. Clearly identify "
        "information that could not be verified."
    ),
    expected_output=(
        "Structured website research for all three competitors, "
        "with observed facts, differentiators, and source URLs."
    ),
    agent=site_scraper,
)

pricing_task = Task(
    description=(
        "Analyze pricing for these competitors: {competitors}. "
        "Use the Website Scraper tool to inspect relevant pages. "
        "Compare plans, published prices, billing periods, and included "
        "features when available. Never invent prices. Mark unavailable "
        "pricing as 'Not found' and include source URLs."
    ),
    expected_output=(
        "A comparison of competitor pricing, plans, billing terms, "
        "included features, and source URLs."
    ),
    agent=pricing_analyst,
)

news_task = Task(
    description=(
        "Investigate recent publicly available announcements, product "
        "launches, partnerships, and relevant developments for these "
        "competitors: {competitors}. Use DuckDuckGo Search. Search using "
        "the domain and company information where possible. Include "
        "source URLs and dates when available. Do not invent news."
    ),
    expected_output=(
        "A competitor news summary containing developments, dates, "
        "source URLs, and any evidence gaps."
    ),
    agent=news_analyst,
)

swot_task = Task(
    description=(
        "Prepare a competitor intelligence report for: {competitors}. "
        "Use the website research, pricing analysis, and news research "
        "provided in the task context. Include: "
        "1. Executive summary. "
        "2. Competitor comparison table. "
        "3. SWOT analysis with Strengths, Weaknesses, Opportunities, "
        "and Threats. "
        "4. Evidence-backed strategic recommendations. "
        "5. Source URLs and research limitations. "
        "Do not present assumptions as verified facts. "
        "Return the complete report in Markdown."
    ),
    expected_output=(
        "A complete Markdown competitor intelligence report with "
        "comparison tables, SWOT analysis, recommendations, and sources."
    ),
    agent=strategist,
    context=[site_research_task, pricing_task, news_task],
)

competitor_crew = Crew(
    agents=[
        site_scraper,
        pricing_analyst,
        news_analyst,
        strategist,
    ],
    tasks=[
        site_research_task,
        pricing_task,
        news_task,
        swot_task,
    ],
    process=Process.hierarchical,
    manager_agent=manager_agent,
    verbose=True,
)


async def run_competitor(competitors: list[str]) -> str:
    result = await competitor_crew.kickoff_async(
        inputs={"competitors": competitors}
    )
    return result.raw
''',
    'meeting_notes': r'''from crewai import Agent, Crew, Process, Task



class TranscriptNotFoundError(Exception):
    """Raised when the local meeting transcript is missing."""


class EmptyTranscriptError(Exception):
    """Raised when the local meeting transcript has no content."""


summarizer = Agent(
    role="Meeting Summarizer",
    goal="Summarize the meeting transcript in exactly five concise lines",
    backstory=(
        "You are a meeting analyst who identifies the main topics, "
        "important updates, and outcomes without adding unsupported facts."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    memory=False,
)

action_finder = Agent(
    role="Meeting Action Item Analyst",
    goal="Extract action items, owners, and due dates from the transcript",
    backstory=(
        "You identify tasks agreed upon during meetings. "
        "You record the responsible person and due date when explicitly "
        "stated, and mark missing information as Not specified."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    memory=False,
)

decision_logger = Agent(
    role="Meeting Decision Analyst",
    goal="Identify and record decisions explicitly made during the meeting",
    backstory=(
        "You carefully distinguish confirmed decisions from suggestions, "
        "open questions, and proposals that have not been approved."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    memory=False,
)

formatter = Agent(
    role="Meeting Notes Formatter",
    goal="Produce a complete, well-organized Markdown meeting notes document",
    backstory=(
        "You are a professional meeting documentation specialist. "
        "You combine summaries, action items, and decisions into a clear "
        "document without losing details or inventing information."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    memory=False,
)

summary_task = Task(
    description=(
        "Read the following meeting transcript:\n\n{transcript}\n\n"
        "Summarize the meeting in exactly five concise lines. "
        "Capture the main topics, important updates, and outcomes. "
        "Do not invent information."
    ),
    expected_output="A meeting summary containing exactly five concise lines.",
    agent=summarizer,
    async_execution=True,
)

action_task = Task(
    description=(
        "Analyze the meeting transcript:\n\n{transcript}\n\n"
        "Extract every explicitly stated action item. For each item, "
        "identify the task, owner, and due date. If the owner or due date "
        "is missing, write 'Not specified'. Do not infer assignments "
        "or deadlines that were not stated."
    ),
    expected_output=(
        "A structured list of action items, owners, and due dates. "
        "If there are no action items, explicitly state that."
    ),
    agent=action_finder,
    async_execution=True,
)

decision_task = Task(
    description=(
        "Analyze the meeting transcript:\n\n{transcript}\n\n"
        "Extract decisions that were explicitly made or approved. "
        "Separate confirmed decisions from proposals and unresolved "
        "questions. Do not present a suggestion as an approved decision."
    ),
    expected_output=(
        "A list of confirmed decisions, with relevant context. "
        "Clearly state when no confirmed decisions were found."
    ),
    agent=decision_logger,
    async_execution=True,
)

formatting_task = Task(
    description=(
        "Create the final meeting notes in Markdown using the results "
        "of the summary, action-item, and decision tasks.\n\n"
        "Use these sections:\n"
        "# Meeting Notes\n"
        "## Summary\n"
        "## Action Items\n"
        "## Decisions Made\n"
        "## Open Questions (if any)\n\n"
        "Include a Markdown table for action items with columns "
        "Task, Owner, and Due Date. Preserve missing information "
        "as 'Not specified'. Do not invent facts. Return only "
        "the completed Markdown document."
    ),
    expected_output=(
        "A polished Markdown meeting notes document containing "
        "the summary, action items, decisions, and relevant open questions."
    ),
    agent=formatter,
    context=[
        summary_task,
        action_task,
        decision_task,
    ],
    async_execution=False,
)

meeting_notes_crew = Crew(
    agents=[
        summarizer,
        action_finder,
        decision_logger,
        formatter,
    ],
    tasks=[
        summary_task,
        action_task,
        decision_task,
        formatting_task,
    ],
    process=Process.sequential,
    verbose=True,
)


async def run_meeting_notes(transcript: str) -> str:
    transcript = transcript.strip()
    if not transcript:
        raise EmptyTranscriptError("Transcript cannot be empty.")

    result = await meeting_notes_crew.kickoff_async(
        inputs={"transcript": transcript}
    )
    return result.raw
''',
    'data_report': r'''import json
import logging
import io

import pandas as pd
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


@tool("Analyze Sales CSV")
def analyze_sales_csv(csv_content: str) -> str:
    """Analyze supplied CSV text; it must include a sales_amount column."""
    if not csv_content or not csv_content.strip():
        return "Error: CSV content is empty."

    try:
        df = pd.read_csv(io.StringIO(csv_content))

        if df.empty:
            return "Error: The supplied CSV contains no records."

        if "sales_amount" not in df.columns:
            return (
                "Error: Required column 'sales_amount' is missing. "
                f"Available columns: {list(df.columns)}"
            )

        original_count = len(df)
        df["sales_amount"] = pd.to_numeric(
            df["sales_amount"], errors="coerce"
        )

        valid_sales = df["sales_amount"].dropna()

        if valid_sales.empty:
            return "Error: No valid numeric sales_amount values found."

        total_sales = float(valid_sales.sum())
        average_sales = float(valid_sales.mean())
        highest_sale = float(valid_sales.max())
        lowest_sale = float(valid_sales.min())

        findings = [
            f"Total sales across valid records: {total_sales:.2f}",
            f"Average sales per valid record: {average_sales:.2f}",
            f"Highest individual sale: {highest_sale:.2f}",
        ]

        result = {
            "row_count": original_count,
            "valid_sales_records": int(len(valid_sales)),
            "invalid_sales_records": int(original_count - len(valid_sales)),
            "columns": list(df.columns),
            "total_sales": total_sales,
            "average_sales": average_sales,
            "highest_sale": highest_sale,
            "lowest_sale": lowest_sale,
            "top_three_findings": findings,
            "limitations": (
                ["Some sales_amount values were missing or non-numeric."]
                if len(valid_sales) < original_count
                else []
            ),
        }

        return json.dumps(result, ensure_ascii=False)

    except (pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as error:
        logger.exception("Could not analyze supplied CSV text")
        return f"Error analyzing CSV: {type(error).__name__}"


class SalesAnalysis(BaseModel):
    row_count: int = Field(description="Number of sales records")
    columns: list[str] = Field(description="CSV column names")
    total_sales: float = Field(description="Sum of the sales amount column")
    average_sales: float = Field(description="Average sales amount")
    highest_sale: float = Field(description="Highest individual sales amount")
    lowest_sale: float = Field(description="Lowest individual sales amount")
    top_three_findings: list[str] = Field(
        description="Three concise, evidence-based findings"
    )
    limitations: list[str] = Field(
        description="Missing data or analytical limitations"
    )


data_analyst = Agent(
    role="Sales Data Analyst",
    goal=(
        "Analyze sales data accurately and produce structured, "
        "evidence-based statistics."
    ),
    backstory=(
        "You are a data analyst experienced in pandas and numerical "
        "validation. You use the supplied analysis tool rather than "
        "guessing statistics."
    ),
    tools=[analyze_sales_csv],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
    memory=False,
)

insight_writer = Agent(
    role="Sales Insight Writer",
    goal="Explain the three most important findings from the sales data",
    backstory=(
        "You turn numerical results into clear, concise business insights. "
        "You use only the supplied statistics and avoid unsupported claims."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    memory=False,
)

sales_reviewer = Agent(
    role="Sales Report Reviewer",
    goal="Verify numerical claims and improve the accuracy of the report",
    backstory=(
        "You are a meticulous reviewer. You compare every reported number "
        "with the supplied analysis, flag unsupported conclusions, and "
        "preserve the distinction between facts and interpretations."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    memory=False,
)

sales_analysis_task = Task(
    description=(
        "Analyze the CSV text supplied in csv_text using the Analyze Sales CSV tool. "
        "Pass the complete CSV text to the tool as csv_content. "
        "The CSV must contain a numeric sales_amount column. "
        "Calculate the statistics and report data-quality limitations. "
        "Do not invent or estimate missing values. CSV text: {csv_text}"
    ),
    expected_output=(
        "Validated sales statistics including row count, columns, "
        "total, average, highest and lowest sale, findings, and limitations."
    ),
    agent=data_analyst,
    output_pydantic=SalesAnalysis,
)

insight_task = Task(
    description=(
        "Using the structured sales analysis in the preceding task, "
        "write the top three business findings. Explain what the numbers "
        "show, include the relevant figures, and identify limitations. "
        "Do not invent causes, trends, or comparisons that the data "
        "does not support."
    ),
    expected_output=(
        "Three numbered findings with supporting numerical evidence "
        "and a short explanation of each."
    ),
    agent=insight_writer,
    context=[sales_analysis_task],
)

sales_review_task = Task(
    description=(
        "Review the structured analysis and the written insights. "
        "Check every numerical claim against the analysis, correct "
        "inconsistencies, and remove unsupported conclusions. "
        "Produce the final Markdown report with these sections: "
        "Executive Summary, Sales Statistics, Top Three Findings, "
        "Data Quality and Limitations. Use a Markdown table for "
        "the statistics. Return only the final report."
    ),
    expected_output=(
        "A verified Markdown sales report with accurate figures, "
        "three findings, and clearly stated limitations."
    ),
    agent=sales_reviewer,
    context=[sales_analysis_task, insight_task],
)

data_report_crew = Crew(
    agents=[
        data_analyst,
        insight_writer,
        sales_reviewer,
    ],
    tasks=[
        sales_analysis_task,
        insight_task,
        sales_review_task,
    ],
    process=Process.sequential,
    verbose=True,
)


async def run_data_report(csv_text: str) -> str:
    result = await data_report_crew.kickoff_async(
        inputs={"csv_text": csv_text}
    )
    return result.raw
''',
    'customer_support': r'''
from typing import Literal

from pydantic import BaseModel
from crewai.flow import Flow, start, listen, router, or_



class CustomerSupportState(BaseModel):
    ticket_text: str = ""
    category: str = ""
    priority: str = ""
    resolution: str = ""


class CustomerSupportFlow(Flow[CustomerSupportState]):

    @start()
    def receive_ticket(self):
        print("Receiving ticket...")
        return self.state.ticket_text

    @listen(receive_ticket)
    def categorize_ticket(self, ticket_text):

        prompt = f"""
        Classify this customer support ticket into ONE category:

        billing: Payment, refund, invoice, subscription issues.
        account_access: Login, password, authentication issues.
        other: Technical issues, feature requests, other problems.

        Return ONLY one category:
        billing, account_access, or other.

        Ticket: {ticket_text}
        """

        response = llm.call(prompt)
        category = str(response).strip().lower()

        allowed = {"billing", "account_access", "other"}

        if category not in allowed:
            raise ValueError(f"Invalid category: {category}")

        self.state.category = category
        print("Category:", category)

        return category

    @router(categorize_ticket)
    def route_by_category(self) -> Literal[
        "billing", "account_access", "other"
    ]:
        return self.state.category

    def generate_resolution(self, category, priority):

        prompt = f"""
        You are a professional customer support representative.

        Customer ticket: {self.state.ticket_text}
        Category: {category}
        Priority: {priority}

        Understand the customer's issue and provide:
        1. A polite acknowledgement.
        2. A helpful explanation.
        3. Practical next steps.

        Do not claim that any action has already been completed.
        """

        return str(llm.call(prompt)).strip()

    @listen("billing")
    def handle_billing(self):
        print("Billing handler activated")

        self.state.priority = "high"

        return self.generate_resolution("Billing", "High")

    @listen("account_access")
    def handle_access(self):
        print("Account access handler activated")

        self.state.priority = "high"

        return self.generate_resolution("Account Access", "High")

    @listen("other")
    def handle_other(self):
        print("Other handler activated")

        self.state.priority = "normal"

        return self.generate_resolution("Technical / Feature", "Normal")

    @listen(or_(handle_billing, handle_access, handle_other))
    def resolve_ticket(self, resolution):

        self.state.resolution = resolution

        print("Ticket resolved")

        return {
            "category": self.state.category,
            "priority": self.state.priority,
            "resolution": self.state.resolution
        }


async def run_customer_support(ticket_text: str):

    flow = CustomerSupportFlow()

    await flow.kickoff_async(
        inputs={"ticket_text": ticket_text}
    )

    return {
        "category": flow.state.category,
        "priority": flow.state.priority,
        "resolution": flow.state.resolution
    }
''',
    'resume_screening': r'''
import re

from pydantic import BaseModel, Field
from crewai.flow.flow import Flow, start, listen, router, or_



# -----------------------------------------
# FLOW STATE
# -----------------------------------------

class ResumeState(BaseModel):
    job_description: str = ""
    resume_text: str = ""
    score: float = 0.0
    decision: str = ""
    strengths: str = ""
    gaps: str = ""
    rejection_email: str = ""
    result: dict = Field(default_factory=dict)


# -----------------------------------------
# RESUME SCREENING FLOW
# -----------------------------------------

class ResumeScreeningFlow(Flow[ResumeState]):

    # STEP 1: LOAD RESUME

    @start()
    def load_resumes(self):

        print("\n[1] Loading resume...")

        return self.state.resume_text

    # STEP 2: SCORE RESUME

    @listen(load_resumes)
    def score_resume(self, resume_text):

        print("\n[2] Scoring resume...")

        prompt = f"""
        You are an expert resume evaluator.

        Evaluate the resume against the job description.

        JOB DESCRIPTION:
        {self.state.job_description}

        RESUME:
        {resume_text}

        Evaluate only job-related qualifications:
        - Relevant skills
        - Education requirements
        - Relevant experience
        - Projects
        - Technical knowledge

        Do not consider age, gender, religion, caste,
        ethnicity, disability, or other protected traits.

        Give a score between 0 and 10.

        Return ONLY a numeric score.
        Example: 8.5
        """

        response = str(llm.call(prompt)).strip()

        match = re.search(
            r"(?:10(?:\.0+)?|[0-9](?:\.\d+)?)",
            response
        )

        if not match:
            raise ValueError(
                f"Invalid resume score returned: {response}"
            )

        score = float(match.group())

        if not 0 <= score <= 10:
            raise ValueError("Score must be between 0 and 10")

        self.state.score = score

        print(f"Resume score: {score}/10")

        return score

    # STEP 3: ROUTER

    @router(score_resume)
    def check_score(self):

        print("\n[3] Checking resume score...")

        if self.state.score >= 7:

            print("ROUTER: SHORTLIST")

            return "shortlist"

        else:

            print("ROUTER: REJECT")

            return "reject"

    # -------------------------------------
    # STEP 4A: SHORTLIST HANDLER
    # -------------------------------------

    @listen("shortlist")
    def handle_shortlist(self):

        print("\n[4A] Shortlist handler activated")

        prompt = f"""
        Analyze this resume against the job description.

        JOB DESCRIPTION:
        {self.state.job_description}

        RESUME:
        {self.state.resume_text}

        Provide:

        1. Key strengths relevant to the role.
        2. Missing skills or experience gaps.
        3. Areas the recruiter should verify.

        Base your analysis only on job-related evidence.
        Do not infer personal characteristics.

        Keep the response concise.
        """

        response = str(llm.call(prompt)).strip()

        self.state.strengths = response
        self.state.decision = "shortlist"

        print("Resume shortlisted for recruiter review")

        return response

    # -------------------------------------
    # STEP 4B: REJECTION HANDLER
    # -------------------------------------

    @listen("reject")
    def handle_rejection(self):

        print("\n[4B] Rejection handler activated")

        prompt = f"""
        Draft a polite and professional rejection email.

        JOB DESCRIPTION:
        {self.state.job_description}

        RESUME:
        {self.state.resume_text}

        Requirements:

        - Thank the candidate for applying.
        - Politely explain that the application
          is not being shortlisted for this role.
        - Keep the message respectful.
        - Do not mention automated scores.
        - Do not send the email.

        This is only a draft for recruiter review.
        """

        response = str(llm.call(prompt)).strip()

        self.state.rejection_email = response
        self.state.decision = "reject"

        print("Rejection email drafted")

        return response

    # -------------------------------------
    # STEP 5: SAVE RESULTS
    # -------------------------------------

    @listen(
        or_(
            handle_shortlist,
            handle_rejection
        )
    )
    def save_results(self):

        print("\n[5] Saving screening results")

        self.state.result = {
            "score": self.state.score,
            "decision": self.state.decision,
            "strengths_and_gaps": self.state.strengths,
            "rejection_email": self.state.rejection_email
        }

        print("Results saved successfully")

        return self.state.result


# -----------------------------------------
# WORKFLOW EXECUTION
# -----------------------------------------

def run_resume_screening(job_description, resume_text):

    flow = ResumeScreeningFlow()

    flow.kickoff(
        inputs={
            "job_description": job_description,
            "resume_text": resume_text
        }
    )

    if not flow.state.decision:

        raise RuntimeError(
            "Resume screening handler was not executed."
        )

    return {
        "score": flow.state.score,
        "decision": flow.state.decision,
        "strengths_and_gaps": flow.state.strengths,
        "rejection_email": flow.state.rejection_email
    }
''',
    'issue_tracker': r'''
from typing import Literal

from pydantic import BaseModel, Field
from crewai.flow.flow import Flow, start, listen, router, or_



# -----------------------------------------
# FLOW STATE
# -----------------------------------------

class IssueState(BaseModel):
    issue_title: str = ""
    issue_body: str = ""
    documentation: str = ""
    category: str = ""
    label: str = ""
    comment: str = ""
    result: dict = Field(default_factory=dict)


# -----------------------------------------
# ISSUE TRACKER FLOW
# -----------------------------------------

class IssueTrackerFlow(Flow[IssueState]):

    # STEP 1: READ ISSUE

    @start()
    def read_issue(self):

        print("\n[1] Reading issue...")

        return {
            "title": self.state.issue_title,
            "body": self.state.issue_body
        }

    # STEP 2: CLASSIFY ISSUE

    @listen(read_issue)
    def classify_issue(self, issue):

        print("\n[2] Classifying issue...")

        prompt = f"""
        You are an issue tracker classification assistant.

        Read the following issue.

        TITLE:
        {issue["title"]}

        BODY:
        {issue["body"]}

        Classify it into exactly ONE category:

        bug:
        Software errors, crashes, broken functionality,
        unexpected behavior and defects.

        feature:
        New functionality, improvements and enhancement requests.

        question:
        Questions about usage, documentation,
        configuration and existing functionality.

        Return ONLY one category:
        bug, feature, or question.
        """

        response = str(llm.call(prompt)).strip().lower()

        category = response.split()[0].strip("`'\".,:;") if response else ""

        allowed_categories = {"bug", "feature", "question"}

        if category not in allowed_categories:
            raise ValueError(
                f"Invalid issue category returned: {response}"
            )

        self.state.category = category

        print("Issue category:", category)

        return category

    # STEP 3: ROUTER

    @router(classify_issue)
    def route_type(self) -> Literal["bug", "feature", "question"]:

        print("\n[3] Routing issue...")

        return self.state.category

    # -------------------------------------
    # STEP 4A: BUG HANDLER
    # -------------------------------------

    @listen("bug")
    def handle_bug(self):

        print("\n[4A] Bug handler activated")

        prompt = f"""
        You are a software bug analysis assistant.

        Issue title:
        {self.state.issue_title}

        Issue description:
        {self.state.issue_body}

        Analyze the bug and provide:

        1. Severity: Critical, High, Medium or Low.
        2. Possible cause of the issue.
        3. Recommended debugging steps.
        4. Suggested resolution.

        Base your analysis on the available issue details.
        Clearly identify assumptions.

        Return a concise and structured response.
        """

        response = str(llm.call(prompt)).strip()

        self.state.label = "bug"
        self.state.comment = response

        return response

    # -------------------------------------
    # STEP 4B: FEATURE HANDLER
    # -------------------------------------

    @listen("feature")
    def handle_feature(self):

        print("\n[4B] Feature handler activated")

        prompt = f"""
        You are a product management assistant.

        Issue title:
        {self.state.issue_title}

        Issue description:
        {self.state.issue_body}

        Convert this feature request into a user story.

        Use this format:

        User Story:
        As a [type of user],
        I want [feature],
        so that [benefit].

        Acceptance Criteria:
        1. ...
        2. ...
        3. ...

        Keep it clear and practical.
        Do not invent requirements that are not supported.
        """

        response = str(llm.call(prompt)).strip()

        self.state.label = "feature"
        self.state.comment = response

        return response

    # -------------------------------------
    # STEP 4C: QUESTION HANDLER
    # -------------------------------------

    @listen("question")
    def handle_question(self):

        print("\n[4C] Question handler activated")

        if not self.state.documentation.strip():

            response = (
                "No documentation was provided. "
                "Please provide the relevant documentation "
                "to generate a reliable answer."
            )

        else:

            prompt = f"""
            You are a technical documentation assistant.

            Answer the user's question using ONLY
            the provided documentation.

            ISSUE TITLE:
            {self.state.issue_title}

            QUESTION:
            {self.state.issue_body}

            DOCUMENTATION:
            {self.state.documentation}

            Instructions:
            1. Give a clear and helpful answer.
            2. Use information supported by the documentation.
            3. Do not invent facts.
            4. If the documentation does not contain
               the answer, clearly say so.

            Keep the response concise.
            """

            response = str(llm.call(prompt)).strip()

        self.state.label = "question"
        self.state.comment = response

        return response

    # -------------------------------------
    # STEP 5: POST REPLY
    # -------------------------------------

    @listen(
        or_(
            handle_bug,
            handle_feature,
            handle_question
        )
    )
    def post_reply(self):

        print("\n[5] Preparing issue label and comment...")

        self.state.result = {
            "issue_title": self.state.issue_title,
            "category": self.state.category,
            "label": self.state.label,
            "comment": self.state.comment
        }

        print("Issue processing completed")

        return self.state.result


# -----------------------------------------
# WORKFLOW EXECUTION
# -----------------------------------------

def run_issue_tracker(issue_title, issue_body, documentation=""):

    flow = IssueTrackerFlow()

    flow.kickoff(
        inputs={
            "issue_title": issue_title,
            "issue_body": issue_body,
            "documentation": documentation
        }
    )

    if not flow.state.result:
        raise RuntimeError("Issue tracker handler was not executed.")

    return flow.state.result
''',
    'content_repurposing': r'''
from pydantic import BaseModel, Field
from crewai.flow.flow import Flow, start, listen, and_



# -----------------------------------------
# FLOW STATE
# -----------------------------------------

class ContentState(BaseModel):
    article_text: str = ""
    extracted_points: str = ""

    linkedin_post: str = ""
    twitter_thread: str = ""
    newsletter: str = ""

    result: dict = Field(default_factory=dict)


# -----------------------------------------
# CONTENT REPURPOSING FLOW
# -----------------------------------------

class ContentRepurposingFlow(Flow[ContentState]):

    # STEP 1: LOAD ARTICLE

    @start()
    def load_article(self):

        print("\n[1] Loading article...")

        if not self.state.article_text.strip():
            raise ValueError("Article text cannot be empty.")

        return self.state.article_text

    # STEP 2: EXTRACT KEY POINTS

    @listen(load_article)
    def extract_points(self, article_text):

        print("\n[2] Extracting key points...")

        prompt = f"""
        You are an expert content research assistant.

        Read the following article and extract its important information.

        ARTICLE:
        {article_text}

        Extract:
        1. Main topic.
        2. Central message.
        3. Important facts and insights.
        4. Important examples or statistics.
        5. Main conclusions.

        Preserve factual accuracy.
        Do not invent information.

        Present the extracted points clearly.
        """

        response = str(llm.call(prompt)).strip()

        if not response:
            raise ValueError("Could not extract article points.")

        self.state.extracted_points = response

        print("Key points extracted successfully.")

        return response

    # -------------------------------------
    # STEP 3A: LINKEDIN CREW
    # -------------------------------------

    @listen(extract_points)
    def linkedin_crew(self, extracted_points):

        print("\n[3A] LinkedIn Crew activated...")

        prompt = f"""
        You are a professional LinkedIn content writer.

        Create an engaging LinkedIn post using these
        extracted article points:

        {extracted_points}

        Requirements:

        1. Maximum 150 words.
        2. Start with an engaging hook.
        3. Explain the main insight.
        4. Use a professional but conversational tone.
        5. End with a thought-provoking question or CTA.
        6. Add relevant hashtags.

        Do not invent facts or statistics.

        Return only the LinkedIn post.
        """

        response = str(llm.call(prompt)).strip()

        self.state.linkedin_post = response

        print("LinkedIn post generated.")

        return response

    # -------------------------------------
    # STEP 3B: TWITTER CREW
    # -------------------------------------

    @listen(extract_points)
    def twitter_crew(self, extracted_points):

        print("\n[3B] Twitter Crew activated...")

        prompt = f"""
        You are an expert Twitter/X content writer.

        Convert these article points into a
        6-tweet thread:

        {extracted_points}

        Requirements:

        1. Generate exactly 6 tweets.
        2. Each tweet should be concise.
        3. Tweet 1 must have a strong hook.
        4. Each tweet should connect naturally
           with the previous tweet.
        5. Present the important insights.
        6. The final tweet should have a conclusion
           and encourage engagement.
        7. Number tweets from 1/6 to 6/6.

        Preserve factual accuracy.
        Do not invent statistics.

        Return only the Twitter thread.
        """

        response = str(llm.call(prompt)).strip()

        self.state.twitter_thread = response

        print("Twitter thread generated.")

        return response

    # -------------------------------------
    # STEP 3C: NEWSLETTER CREW
    # -------------------------------------

    @listen(extract_points)
    def newsletter_crew(self, extracted_points):

        print("\n[3C] Newsletter Crew activated...")

        prompt = f"""
        You are a professional newsletter writer.

        Create a newsletter section using these
        extracted article points:

        {extracted_points}

        Required format:

        Introduction:
        Write an engaging introduction to the topic.

        Key Highlights:
        - Highlight 1
        - Highlight 2
        - Highlight 3

        Requirements:

        1. Keep the introduction informative.
        2. Include exactly 3 key bullet points.
        3. Use simple and engaging language.
        4. Preserve the original meaning.
        5. Do not invent facts or statistics.

        Return only the newsletter content.
        """

        response = str(llm.call(prompt)).strip()

        self.state.newsletter = response

        print("Newsletter generated.")

        return response

    # -------------------------------------
    # STEP 4: PUBLISH PACK
    # -------------------------------------

    @listen(
        and_(
            linkedin_crew,
            twitter_crew,
            newsletter_crew
        )
    )
    def publish_pack(self):

        print("\n[4] Preparing final content pack...")

        self.state.result = {
            "linkedin_post": self.state.linkedin_post,
            "twitter_thread": self.state.twitter_thread,
            "newsletter": self.state.newsletter
        }

        # Save all three files

        output_files = {
            "linkedin_post.md": self.state.linkedin_post,
            "twitter_thread.md": self.state.twitter_thread,
            "newsletter.md": self.state.newsletter
        }

        for filename, content in output_files.items():

            output_path = PROJECT_ROOT / filename

            output_path.write_text(
                content,
                encoding="utf-8"
            )

            print(f"Saved: {filename}")

        print("Content repurposing completed.")

        return self.state.result


# -----------------------------------------
# WORKFLOW EXECUTION
# -----------------------------------------

def run_content_repurposing(article_text):

    flow = ContentRepurposingFlow()

    flow.kickoff(
        inputs={
            "article_text": article_text
        }
    )

    if not flow.state.result:
        raise RuntimeError(
            "Content repurposing workflow was not completed."
        )

    return flow.state.result
''',
    'lead_qualification': r'''
import csv
import re
import ipaddress
import socket
import ssl
import certifi
from urllib.error import HTTPError, URLError

from html.parser import HTMLParser
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field
from crewai.flow.flow import Flow, start, listen, router, or_



# -----------------------------------------
# HTML TEXT EXTRACTOR
# -----------------------------------------

class WebsiteTextParser(HTMLParser):

    def __init__(self):
        super().__init__()
        self.text_parts = []
        self.skip_content = False

    def handle_starttag(self, tag, attrs):

        if tag in ("script", "style", "noscript", "svg"):
            self.skip_content = True

    def handle_endtag(self, tag):

        if tag in ("script", "style", "noscript", "svg"):
            self.skip_content = False

    def handle_data(self, data):

        if not self.skip_content:
            text = data.strip()

            if text:
                self.text_parts.append(text)


# -----------------------------------------
# WEBSITE SCRAPER
# -----------------------------------------


def scrape_website(website):

    parsed = urlparse(website)

    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("A valid HTTP or HTTPS website is required.")

    hostname = parsed.hostname.lower()

    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("Local websites are not allowed.")

    try:
        addresses = socket.getaddrinfo(hostname, None)

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])

            if not ip.is_global:
                raise ValueError(
                    "Private or local website addresses are not allowed."
                )

    except socket.gaierror:
        raise ValueError("Could not resolve website address.")

    request = Request(
        website,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml"
        }
    )

    try:

        context = ssl.create_default_context(
            cafile=certifi.where()
        )

        with urlopen(
            request,
            timeout=15,
            context=context
        ) as response:

            content_type = response.headers.get(
                "Content-Type", ""
            )

            if "text/html" not in content_type.lower():
                raise ValueError("Website did not return HTML.")

            html = response.read(1_000_000).decode(
                response.headers.get_content_charset() or "utf-8",
                errors="replace"
            )

    except HTTPError as error:

        if error.code == 403:
            print("Website blocked scraping. Using supplied company description.")
            return ""

        raise ValueError(
            f"Website returned HTTP error {error.code}."
        )

    except URLError as error:

        raise ValueError(
            f"Website connection failed: {error.reason}"
        )

    parser = WebsiteTextParser()
    parser.feed(html)

    website_text = " ".join(parser.text_parts)

    return website_text[:12000]



# -----------------------------------------
# FLOW STATE
# -----------------------------------------

class LeadState(BaseModel):

    lead_name: str = ""
    website: str = ""
    company_description: str = ""

    website_content: str = ""
    enriched_info: str = ""

    category: str = ""
    label: str = ""

    outreach_email: str = ""
    nurture_tips: str = ""
    action: str = ""

    result: dict = Field(default_factory=dict)


# -----------------------------------------
# LEAD QUALIFICATION FLOW
# -----------------------------------------

class LeadQualificationFlow(Flow[LeadState]):

    # STEP 1: CAPTURE LEAD

    @start()
    def capture_lead(self):

        print("\n[1] Capturing lead...")

        print("Lead name:", self.state.lead_name)
        print("Website:", self.state.website)

        return self.state.website

    # STEP 2: ENRICH LEAD

    @listen(capture_lead)
    def enrich_lead(self, website):

        print("\n[2] Enrich Crew activated...")

        website_content = scrape_website(website)

        if not website_content:
            if not self.state.company_description.strip():
                raise ValueError(
                    "Website blocked scraping. Please provide "
                    "a company_description in the POST request."
                )

            website_content = self.state.company_description

        self.state.website_content = website_content
        self.state.enriched_info = website_content

    @router(enrich_lead)
    def score_lead(self):

        print("\n[3] Scoring lead...")

        prompt = f"""
        You are an experienced sales qualification assistant.

        Evaluate the following lead.

        LEAD NAME:
        {self.state.lead_name}

        WEBSITE:
        {self.state.website}

        ENRICHED COMPANY INFORMATION:
        {self.state.enriched_info}

        Classify the lead into exactly ONE category:

        HOT:
        Strong evidence of a relevant business need,
        clear product fit and buying interest or intent.

        WARM:
        Potential product fit, but buying interest
        or timing is not yet established.

        COLD:
        Little evidence of relevant product fit
        or a current business opportunity.

        Do not infer buying intent from company size,
        location or industry alone.

        Return ONLY one word:
        hot, warm, or cold.
        """

        response = str(llm.call(prompt)).strip().lower()

        match = re.search(r"\b(hot|warm|cold)\b", response)

        if not match:
            raise ValueError(
                f"Invalid lead category returned: {response}"
            )

        category = match.group(1)

        self.state.category = category
        self.state.label = category

        print("Lead category:", category)

        return category

    # -------------------------------------
    # STEP 4A: HOT LEAD
    # -------------------------------------

    @listen("hot")
    def handle_hot(self):

        print("\n[4A] Outreach Crew activated...")

        prompt = f"""
        You are a professional sales outreach assistant.

        Draft a personalized introductory email for this lead.

        LEAD NAME:
        {self.state.lead_name}

        WEBSITE:
        {self.state.website}

        COMPANY INFORMATION:
        {self.state.enriched_info}

        Requirements:

        1. Write a professional subject line.
        2. Personalize the email using verified company information.
        3. Explain how a relevant product or service
           could potentially help the company.
        4. Include a polite call to action.
        5. Keep the email concise.
        6. Do not invent previous interactions or buying intent.

        Draft only. Do not send the email.
        """

        response = str(llm.call(prompt)).strip()

        self.state.outreach_email = response
        self.state.action = "outreach_email_drafted"

        print("Outreach email drafted.")

        return response

    # -------------------------------------
    # STEP 4B: WARM LEAD
    # -------------------------------------

    @listen("warm")
    def handle_warm(self):

        print("\n[4B] Nurture Crew activated...")

        prompt = f"""
        You are a sales lead nurturing assistant.

        Create a weekly nurture tips list for this lead.

        LEAD NAME:
        {self.state.lead_name}

        COMPANY INFORMATION:
        {self.state.enriched_info}

        Provide:

        Week 1: Relevant educational content.
        Week 2: Useful industry insights.
        Week 3: A relevant case study or practical tip.
        Week 4: A helpful follow-up suggestion.

        Keep the recommendations relevant to the
        company's industry and possible business needs.

        Do not invent statistics or claim that
        the company has expressed buying interest.
        """

        response = str(llm.call(prompt)).strip()

        self.state.nurture_tips = response
        self.state.action = "nurture_plan_created"

        print("Nurture plan created.")

        return response

    # -------------------------------------
    # STEP 4C: COLD LEAD
    # -------------------------------------

    @listen("cold")
    def handle_cold(self):

        print("\n[4C] Archiving cold lead...")

        self.state.action = "archived_no_action"

        print("Cold lead archived. No outreach generated.")

        return "Lead archived without outreach."

    # -------------------------------------
    # STEP 5: LOG LEAD
    # -------------------------------------

    @listen(
        or_(
            handle_hot,
            handle_warm,
            handle_cold
        )
    )
    def log_lead(self):

        print("\n[5] Logging lead...")

        self.state.result = {
            "lead_name": self.state.lead_name,
            "website": self.state.website,
            "category": self.state.category,
            "label": self.state.label,
            "action": self.state.action,
            "outreach_email": self.state.outreach_email,
            "nurture_tips": self.state.nurture_tips
        }

        output_path = PROJECT_ROOT / "leads.csv"

        file_exists = output_path.is_file()

        with output_path.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "lead_name",
                    "website",
                    "category",
                    "label",
                    "action",
                    "outreach_email",
                    "nurture_tips"
                ]
            )

            if not file_exists or output_path.stat().st_size == 0:
                writer.writeheader()

            writer.writerow(self.state.result)

        print("Lead saved to leads.csv")

        return self.state.result


# -----------------------------------------
# WORKFLOW EXECUTION
# -----------------------------------------

def run_lead_qualification(
    lead_name,
    website,
    company_description=""
):

    flow = LeadQualificationFlow()

    flow.kickoff(
        inputs={
            "lead_name": lead_name,
            "website": website,
            "company_description": company_description
        }
    )

    if not flow.state.result:
        raise RuntimeError(
            "Lead qualification workflow was not completed."
        )

    return flow.state.result
''',
    'approval_report': r'''
from pathlib import Path

from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process

from crewai.flow.flow import Flow, start, listen, router, or_
from crewai.flow.human_feedback import human_feedback, HumanFeedbackResult



# -----------------------------------------
# FLOW STATE
# -----------------------------------------

class ApprovalState(BaseModel):

    topic: str = ""
    audience: str = ""

    research: str = ""
    draft: str = ""
    feedback: str = ""

    decision: str = ""
    revision_count: int = 0

    final_report: str = ""
    result: dict = Field(default_factory=dict)


# -----------------------------------------
# APPROVAL REPORT FLOW
# -----------------------------------------

class ApprovalReportFlow(Flow[ApprovalState]):

    # STEP 1: COLLECT TOPIC

    @start()
    def collect_topic(self):

        print("\n[1] Collecting report topic...")

        print("Topic:", self.state.topic)
        print("Audience:", self.state.audience)

        return self.state.topic

    # -------------------------------------
    # STEP 2: RESEARCH CREW
    # -------------------------------------

    @listen(collect_topic)
    def research(self, topic):

        print("\n[2] Research Crew activated...")

        background_agent = Agent(
            role="Background Researcher",
            goal="Explain the background and context of the topic.",
            backstory=(
                "You are an experienced researcher who provides "
                "clear and accurate background information."
            ),
            llm=llm,
            verbose=True
        )

        evidence_agent = Agent(
            role="Evidence Researcher",
            goal="Identify relevant evidence, facts and supporting sources.",
            backstory=(
                "You carefully distinguish verified facts from "
                "assumptions and never invent citations."
            ),
            llm=llm,
            verbose=True
        )

        audience_agent = Agent(
            role="Audience Researcher",
            goal="Identify what the intended audience needs to understand.",
            backstory=(
                "You specialize in presenting complex information "
                "in a way that is useful to the target audience."
            ),
            llm=llm,
            verbose=True
        )

        background_task = Task(
            description=f"""
            Research the background of this topic:

            TOPIC: {topic}

            AUDIENCE: {self.state.audience}

            Explain:
            1. Introduction and background.
            2. Importance of the topic.
            3. Main concepts.
            4. Current challenges.

            Do not invent statistics or sources.
            """,
            expected_output="Detailed background research.",
            agent=background_agent
        )

        evidence_task = Task(
            description=f"""
            Identify important facts and evidence related to:

            TOPIC: {topic}

            AUDIENCE: {self.state.audience}

            Include:
            1. Relevant facts and findings.
            2. Supporting evidence.
            3. Relevant examples.
            4. Reliable source names where known.

            Never fabricate source URLs, statistics or quotations.
            Clearly mark facts that require external verification.
            """,
            expected_output="Evidence and supporting research.",
            agent=evidence_agent
        )

        audience_task = Task(
            description=f"""
            Analyze the topic from the perspective of:

            AUDIENCE: {self.state.audience}

            TOPIC: {topic}

            Identify:
            1. Important points for the audience.
            2. Practical implications.
            3. Questions the report should answer.
            4. Recommended structure.
            """,
            expected_output="Audience-focused research summary.",
            agent=audience_agent
        )

        research_crew = Crew(
            agents=[
                background_agent,
                evidence_agent,
                audience_agent
            ],
            tasks=[
                background_task,
                evidence_task,
                audience_task
            ],
            process=Process.sequential,
            verbose=True
        )

        response = research_crew.kickoff()

        self.state.research = str(response)

        print("Research completed.")

        return self.state.research

    # -------------------------------------
    # STEP 3: WRITING CREW
    # -------------------------------------

    @listen(research)
    def write_report(self, research):

        print("\n[3] Writing Crew activated...")

        writer = Agent(
            role="Professional Report Writer",
            goal="Create a complete, clear and professional report.",
            backstory=(
                "You are an expert report writer who transforms "
                "research into structured professional documents."
            ),
            llm=llm,
            verbose=True
        )

        writing_task = Task(
            description=f"""
            Write a professional report using the research below.

            TOPIC:
            {self.state.topic}

            TARGET AUDIENCE:
            {self.state.audience}

            RESEARCH:
            {research}

            Requirements:

            1. Include a suitable title.
            2. Write an introduction.
            3. Explain the main findings.
            4. Include relevant evidence and examples.
            5. Discuss challenges and implications.
            6. Provide recommendations.
            7. End with a conclusion.
            8. Include a references section when sources
               are actually available.

            Do not invent references, statistics or facts.

            Return the complete report in Markdown format.
            """,
            expected_output="Complete professional report in Markdown.",
            agent=writer
        )

        writing_crew = Crew(
            agents=[writer],
            tasks=[writing_task],
            process=Process.sequential,
            verbose=True
        )

        response = writing_crew.kickoff()

        self.state.draft = str(response)

        print("Report draft generated.")

        return self.state.draft

    # -------------------------------------
    # STEP 4: HUMAN REVIEW
    # -------------------------------------

    @human_feedback(
        message=(
            "Review the generated report below.\n"
            "Reply exactly APPROVE to publish it, or REVISE "
            "to request improvements. You may include your "
            "revision instructions after REVISE.\n\n"
        )
    )
    @listen(or_(write_report, "revise"))
    def review_draft(self):

        print("\n[4] Waiting for human review...")

        return self.state.draft

    # -------------------------------------
    # STEP 5: CHECK DECISION
    # -------------------------------------

    @router(review_draft)    
    def check_decision(self, result: HumanFeedbackResult):

        print("\n[5] Checking human decision...")

        feedback = result.feedback.strip()

        self.state.feedback = feedback

        decision = feedback.lower()

    # APPROVAL KEYWORDS
        approval_keywords = [
            "approve",
            "approved",
            "approval",
            "publish",
            "great",
            "good",
            "looks good",
            "perfect",
            "accept"
        ]

    # REVISION KEYWORDS
        revision_keywords = [
            "revise",
            "revision",
            "improve",
            "change",
            "modify",
            "rewrite",
            "update"
        ]

        if any(word in decision for word in approval_keywords):

            self.state.decision = "approved"

            print("Report approved.")

            return "approved"

        elif any(word in decision for word in revision_keywords):

            self.state.decision = "revise"

            self.state.revision_count += 1

            print("Revision requested.")

            return "revise"

        else:

            raise ValueError(
                "Invalid feedback. Enter APPROVE or REVISE "
                "with your instructions."
            )


    # -------------------------------------
    # STEP 6: REVISION CREW
    # -------------------------------------

    @listen("revise")
    def revise_report(self):

        print("\n[6] Revision Crew activated...")

        revision_agent = Agent(
            role="Report Revision Specialist",
            goal="Improve the report using human feedback.",
            backstory=(
                "You are an expert editor who improves reports "
                "while preserving their accuracy and meaning."
            ),
            llm=llm,
            verbose=True
        )

        revision_task = Task(
            description=f"""
            Revise the following report using the reviewer's feedback.

            TOPIC:
            {self.state.topic}

            CURRENT REPORT:
            {self.state.draft}

            HUMAN FEEDBACK:
            {self.state.feedback}

            Requirements:

            1. Address all requested changes.
            2. Improve clarity and structure.
            3. Correct identified issues.
            4. Preserve accurate information.
            5. Do not invent facts or references.
            6. Return the complete revised report in Markdown.

            Do not remove important content without reason.
            """,
            expected_output="Complete revised report in Markdown.",
            agent=revision_agent
        )

        revision_crew = Crew(
            agents=[revision_agent],
            tasks=[revision_task],
            process=Process.sequential,
            verbose=True
        )

        response = revision_crew.kickoff()

        self.state.draft = str(response)

        print("Report revised. Sending back for review.")

        return self.state.draft

    # -------------------------------------
    # STEP 7: PUBLISH APPROVED REPORT
    # -------------------------------------

    @listen("approved")
    def publish_report(self):

        print("\n[7] Publishing approved report...")

        output_path = PROJECT_ROOT / "approval_report_final.md"

        output_path.write_text(
            self.state.draft,
            encoding="utf-8"
        )

        self.state.final_report = self.state.draft

        self.state.result = {
            "topic": self.state.topic,
            "audience": self.state.audience,
            "decision": "approved",
            "revision_count": self.state.revision_count,
            "output_file": output_path.name,
            "report": self.state.final_report
        }

        print("Approved report saved successfully.")

        return self.state.result


# -----------------------------------------
# WORKFLOW EXECUTION
# -----------------------------------------

def run_approval_report(topic, audience):

    flow = ApprovalReportFlow()

    flow.kickoff(
        inputs={
            "topic": topic,
            "audience": audience
        }
    )

    if not flow.state.result:
        raise RuntimeError(
            "Approval Report Flow was not completed."
        )

    return flow.state.result
''',
}


WORKFLOW_MODULES = {
    name: _load_embedded_workflow(name, source)
    for name, source in WORKFLOW_SOURCES.items()
}

# Public workflow functions used by the API endpoints.
run_blog = WORKFLOW_MODULES["blog"].run_blog
run_competitor = WORKFLOW_MODULES["competitor"].run_competitor
run_meeting_notes = WORKFLOW_MODULES["meeting_notes"].run_meeting_notes
run_data_report = WORKFLOW_MODULES["data_report"].run_data_report
run_customer_support = WORKFLOW_MODULES["customer_support"].run_customer_support
run_resume_screening = WORKFLOW_MODULES["resume_screening"].run_resume_screening
run_issue_tracker = WORKFLOW_MODULES["issue_tracker"].run_issue_tracker
run_content_repurposing = WORKFLOW_MODULES["content_repurposing"].run_content_repurposing
run_lead_qualification = WORKFLOW_MODULES["lead_qualification"].run_lead_qualification
run_approval_report = WORKFLOW_MODULES["approval_report"].run_approval_report

EmptyTranscriptError = WORKFLOW_MODULES["meeting_notes"].EmptyTranscriptError


logger = logging.getLogger(__name__)
router = APIRouter()


# --------------------------------------------------
# HELPER: RUN SYNC OR ASYNC WORKFLOW FUNCTIONS
# --------------------------------------------------

async def execute_workflow(function, *args, **kwargs):
    """
    Supports both normal functions and async functions.
    Synchronous functions run in a threadpool so they
    do not directly block FastAPI's event loop.
    """

    if inspect.iscoroutinefunction(function):
        return await function(*args, **kwargs)

    result = await run_in_threadpool(function, *args, **kwargs)

    if inspect.isawaitable(result):
        return await result

    return result


# ==================================================
# AGENT 1: BLOG POST GENERATION
# ==================================================

class BlogInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: StrictStr = Field(min_length=3, max_length=200)


@router.post("/agent1")
async def create_blog(data: BlogInput):
    try:
        blog_text = await execute_workflow(run_blog, data.topic)

        output_path = PROJECT_ROOT / "blog_post.md"
        output_path.write_text(str(blog_text), encoding="utf-8")

        return {
            "success": True,
            "workflow": "Blog Post Crew",
            "topic": data.topic,
            "output_file": output_path.name,
            "blog_post": blog_text,
        }

    except Exception:
        logger.exception("Blog Post Crew failed")
        raise HTTPException(
            status_code=500,
            detail="Blog workflow failed. Check the server terminal.",
        )


# ==================================================
# AGENT 2: COMPETITOR ANALYSIS
# ==================================================

class CompetitorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    competitors: list[AnyHttpUrl] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three competitor website URLs",
    )


@router.post("/agent2")
async def analyze_competitors(data: CompetitorInput):
    try:
        competitors = [str(url) for url in data.competitors]

        report_text = await execute_workflow(
            run_competitor,
            competitors,
        )

        output_path = PROJECT_ROOT / "report.md"
        output_path.write_text(str(report_text), encoding="utf-8")

        return {
            "success": True,
            "workflow": "Competitor Intelligence Crew",
            "competitors": competitors,
            "output_file": output_path.name,
            "report": report_text,
        }

    except Exception:
        logger.exception("Competitor Intelligence Crew failed")
        raise HTTPException(
            status_code=500,
            detail="Competitor analysis failed. Check the server terminal.",
        )


# ==================================================
# AGENT 3: MEETING NOTES
# ==================================================

class MeetingNotesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transcript: StrictStr = Field(
        min_length=1,
        max_length=100000,
        description="Meeting transcript text",
    )

    @field_validator("transcript")
    @classmethod
    def validate_transcript(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Transcript cannot be empty.")
        return value


@router.post("/agent3")
async def create_meeting_notes(data: MeetingNotesInput):
    try:
        notes_text = await execute_workflow(
            run_meeting_notes,
            data.transcript,
        )

        output_path = PROJECT_ROOT / "notes.md"
        output_path.write_text(str(notes_text), encoding="utf-8")

        return {
            "success": True,
            "workflow": "Meeting Notes Crew",
            "output_file": output_path.name,
            "notes": notes_text,
        }

    except EmptyTranscriptError:
        raise HTTPException(
            status_code=400,
            detail="Transcript cannot be empty.",
        )

    except Exception:
        logger.exception("Meeting Notes Crew failed")
        raise HTTPException(
            status_code=500,
            detail="Meeting notes generation failed. Check the server terminal.",
        )


class DataReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv_text: StrictStr = Field(
        min_length=10,
        max_length=1000000,
        description="CSV text containing a sales_amount column",
    )

    @field_validator("csv_text")
    @classmethod
    def validate_csv_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("CSV content cannot be empty.")
        return value


@router.post("/agent4")
async def create_sales_report(data: DataReportInput):
    try:
        report_text = await execute_workflow(
            run_data_report,
            data.csv_text,
        )

        output_path = PROJECT_ROOT / "sales_report.md"
        output_path.write_text(str(report_text), encoding="utf-8")

        return {
            "success": True,
            "workflow": "Data Report Crew",
            "output_file": output_path.name,
            "report": report_text,
        }

    except Exception:
        logger.exception("Data Report Crew failed")
        raise HTTPException(
            status_code=500,
            detail="Sales report generation failed. Check the server terminal.",
        )


# ==================================================
# AGENT 5: CUSTOMER SUPPORT
# ==================================================

class CustomerSupportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: StrictStr = Field(
        min_length=1,
        max_length=5000,
        description="Customer support ticket text",
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Ticket cannot be empty.")

        return value


@router.post("/agent5")
async def customer_support(data: CustomerSupportInput):
    try:
        result = await execute_workflow(
            run_customer_support,
            data.text,
        )

        return {
            "success": True,
            "workflow": "Customer Support Flow",
            "ticket": data.text,
            "category": result["category"],
            "priority": result["priority"],
            "resolution": result["resolution"],
        }

    except Exception:
        logger.exception("Customer Support Flow failed")
        raise HTTPException(
            status_code=500,
            detail="Customer Support workflow failed. Check the server terminal.",
        )


# ==================================================
# AGENT 6: RESUME SCREENING
# ==================================================

class ResumeScreeningInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_description: StrictStr = Field(
        min_length=10,
        max_length=10000,
    )

    resumes: list[StrictStr] = Field(
        min_length=1,
        max_length=100,
        description="List of resume texts. Each item must be a string.",
    )


@router.post("/agent6")
async def screen_resumes(data: ResumeScreeningInput):
    try:
        results = []

        for index, resume in enumerate(data.resumes, start=1):
            resume = resume.strip()

            if not resume:
                raise HTTPException(
                    status_code=422,
                    detail=f"Resume {index} cannot be empty.",
                )

            result = await execute_workflow(
                run_resume_screening,
                job_description=data.job_description,
                resume_text=resume,
            )

            # Support either combined or separate strengths/gaps.
            strengths_and_gaps = result.get("strengths_and_gaps")

            if strengths_and_gaps is None:
                strengths_and_gaps = {
                    "strengths": result.get("strengths", []),
                    "gaps": result.get("gaps", []),
                }

            results.append({
                "resume_id": index,
                "score": result["score"],
                "decision": result["decision"],
                "strengths_and_gaps": strengths_and_gaps,
                "rejection_email": result.get("rejection_email", ""),
            })

        # Save results to CSV.
        output_path = PROJECT_ROOT / "results.csv"

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "resume_id",
                    "score",
                    "decision",
                    "strengths_and_gaps",
                    "rejection_email",
                ],
            )

            writer.writeheader()

            for result in results:
                csv_result = result.copy()
                csv_result["strengths_and_gaps"] = str(
                    csv_result["strengths_and_gaps"]
                )
                writer.writerow(csv_result)

        return {
            "success": True,
            "workflow": "Resume Screening Flow",
            "total_resumes": len(results),
            "results": results,
            "output_file": output_path.name,
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Resume Screening Flow failed")
        raise HTTPException(
            status_code=500,
            detail="Resume screening failed. Check the server terminal.",
        )


# ==================================================
# AGENT 7: ISSUE TRACKER
# ==================================================

class IssueTrackerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_title: StrictStr = Field(
        min_length=3,
        max_length=300,
    )

    issue_body: StrictStr = Field(
        min_length=5,
        max_length=10000,
    )

    documentation: StrictStr = Field(
        default="",
        max_length=20000,
    )


@router.post("/agent7")
async def classify_issue(data: IssueTrackerInput):
    try:
        result = await execute_workflow(
            run_issue_tracker,
            issue_title=data.issue_title,
            issue_body=data.issue_body,
            documentation=data.documentation,
        )

        return {
            "success": True,
            "workflow": "Issue Tracker Flow",
            "issue_title": data.issue_title,
            "category": result["category"],
            "label": result["label"],
            "comment": result["comment"],
        }

    except Exception:
        logger.exception("Issue Tracker Flow failed")
        raise HTTPException(
            status_code=500,
            detail="Issue Tracker workflow failed. Check the server terminal.",
        )


# ==================================================
# AGENT 8: CONTENT REPURPOSING
# ==================================================

class ContentRepurposingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_text: StrictStr = Field(
        min_length=50,
        max_length=30000,
        description="Original article text",
    )


@router.post("/agent8")
async def repurpose_content(data: ContentRepurposingInput):
    try:
        result = await execute_workflow(
            run_content_repurposing,
            article_text=data.article_text,
        )

        return {
            "success": True,
            "workflow": "Content Repurposing Flow",
            "output_files": [
                "linkedin_post.md",
                "twitter_thread.md",
                "newsletter.md",
            ],
            "linkedin_post": result["linkedin_post"],
            "twitter_thread": result["twitter_thread"],
            "newsletter": result["newsletter"],
        }

    except Exception:
        logger.exception("Content Repurposing Flow failed")
        raise HTTPException(
            status_code=500,
            detail="Content repurposing failed. Check the server terminal.",
        )


# ==================================================
# AGENT 9: LEAD QUALIFICATION
# ==================================================

class LeadQualificationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead_name: StrictStr = Field(
        min_length=2,
        max_length=200,
    )

    website: AnyHttpUrl

    company_description: StrictStr = Field(
        default="",
        max_length=10000,
    )


@router.post("/agent9")
async def qualify_lead(data: LeadQualificationInput):
    try:
        result = await execute_workflow(
            run_lead_qualification,
            lead_name=data.lead_name,
            website=str(data.website),
            company_description=data.company_description,
        )

        return {
            "success": True,
            "workflow": "Lead Qualification Flow",
            "lead_name": result["lead_name"],
            "website": result["website"],
            "category": result["category"],
            "label": result["label"],
            "action": result["action"],
            "outreach_email": result.get("outreach_email", ""),
            "nurture_tips": result.get("nurture_tips", ""),
            "output_file": "leads.csv",
        }

    except Exception:
        logger.exception("Lead Qualification Flow failed")
        raise HTTPException(
            status_code=500,
            detail="Lead qualification failed. Check the server terminal.",
        )


# ==================================================
# AGENT 10: APPROVAL REPORT
# ==================================================

class ApprovalReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: StrictStr = Field(
        min_length=3,
        max_length=300,
    )

    audience: StrictStr = Field(
        min_length=2,
        max_length=200,
    )


@router.post("/agent10")
async def create_approval_report(data: ApprovalReportInput):
    try:
        result = await execute_workflow(
            run_approval_report,
            topic=data.topic,
            audience=data.audience,
        )

        return {
            "success": True,
            "workflow": "Approval Report Flow",
            "topic": result["topic"],
            "audience": result["audience"],
            "decision": result["decision"],
            "revision_count": result["revision_count"],
            "output_file": result["output_file"],
            "report": result["report"],
        }

    except Exception:
        logger.exception("Approval Report Flow failed")
        raise HTTPException(
            status_code=500,
            detail="Approval Report Flow failed. Check the server terminal.",
        )


app = FastAPI(
    title="CrewAI Multi-Agent System",
    description="Ten CrewAI workflows exposed through POST endpoints.",
    version="1.0.0",
)
app.include_router(router)


@app.get("/")
async def home():
    return {"message": "CrewAI Agents API is running", "agents": 10}
