# CrewAI Multi-Agent System

A FastAPI application that exposes 10 CrewAI workflows through POST endpoints. The complete workflow implementations are embedded in `app.py`, so the submission repository needs only these three files:

- `app.py`
- `requirements.txt`
- `README.md`

## Requirements

- Python 3.11–3.13
- A Gemini API key
- Internet access for model calls, web search, and website research

## Setup (Windows PowerShell)

Open a terminal in the folder containing these three files.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
uvicorn app:app --host 127.0.0.1 --port 8000
```

For Command Prompt, activate the virtual environment with:

```bat
.venv\Scripts\activate.bat
set GEMINI_API_KEY=YOUR_GEMINI_API_KEY
uvicorn app:app --host 127.0.0.1 --port 8000
```

For macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
uvicorn app:app --host 127.0.0.1 --port 8000
```

**Do not put a real API key in `app.py`, `README.md`, screenshots, or the submitted repository.** Configure it as an environment variable. A local `.env` file can also be used because `app.py` calls `load_dotenv()`, but do not include that file in the submission.

## Open the API

After starting the server:

- API home: `http://127.0.0.1:8000/`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

All 10 agent routes use POST requests and JSON request bodies.

## Agent endpoints

| Endpoint | Purpose | Required JSON fields |
|---|---|---|
| `/agent1` | Blog post generation | `topic` |
| `/agent2` | Competitor intelligence | `competitors` (exactly 3 HTTP/HTTPS URLs) |
| `/agent3` | Meeting notes | `transcript` |
| `/agent4` | Sales data report | `csv_text` |
| `/agent5` | Customer support | `text` |
| `/agent6` | Resume screening | `job_description`, `resumes` |
| `/agent7` | Issue tracker | `issue_title`, `issue_body`; optional `documentation` |
| `/agent8` | Content repurposing | `article_text` |
| `/agent9` | Lead qualification | `lead_name`, `website`; optional `company_description` |
| `/agent10` | Approval report | `topic`, `audience` |

### Example request bodies

**Agent 1**
```json
{
  "topic": "How artificial intelligence is changing education"
}
```

**Agent 2**
```json
{
  "competitors": [
    "https://www.microsoft.com",
    "https://www.google.com",
    "https://www.salesforce.com"
  ]
}
```

**Agent 3**

The transcript is sent directly in the request. No `transcript.txt` file is required.

```json
{
  "transcript": "Meeting topic: Project progress. The team agreed that the prototype will be reviewed by Friday. Ananya will prepare the test plan. The next meeting will be held on Monday."
}
```

**Agent 4**

Send the CSV contents as a string. The CSV must contain a `sales_amount` column. No `sales.csv` file is required.

```json
{
  "csv_text": "order_id,sales_amount\n1,250\n2,400\n3,175"
}
```

**Agent 5**
```json
{
  "text": "I was charged twice for my subscription and need help checking the payment."
}
```

**Agent 6**

Each item in `resumes` must be a string containing resume text, not a JSON object.

```json
{
  "job_description": "We need a Python developer with Python, SQL, FastAPI, REST API, and Git experience.",
  "resumes": [
    "Name: Rahul Sharma. Education: B.Tech Computer Science, 2024. Skills: Python, SQL, FastAPI, Git. Experience: One year as a junior developer.",
    "Name: Priya Reddy. Education: B.Tech Information Technology, 2025. Skills: HTML, CSS, JavaScript, React, Python. Experience: Fresher."
  ]
}
```

**Agent 7**
```json
{
  "issue_title": "Application crashes during login",
  "issue_body": "The application closes after a user enters valid login details.",
  "documentation": "Login requires a registered email address and password."
}
```

**Agent 8**
```json
{
  "article_text": "Paste an article of at least 50 characters here. The workflow will create a LinkedIn post, a six-tweet thread, and newsletter content."
}
```

**Agent 9**
```json
{
  "lead_name": "Example Technologies",
  "website": "https://example.com",
  "company_description": "A technology company that provides software services to business customers."
}
```

**Agent 10**
```json
{
  "topic": "Impact of artificial intelligence on healthcare",
  "audience": "Healthcare professionals and hospital administrators"
}
```

## Notes

1. Agent 3 accepts transcript text in the POST body. Agent 4 accepts CSV text in the POST body. This removes the need for extra input files in the repository.
2. Agent 6 expects `resumes` to be an array of strings. Supplying objects in that array causes a 422 validation response.
3. Agent 9 may need `company_description` when a website blocks automated access.
4. Agent 10 uses CrewAI human feedback. Its workflow may pause for review in the server terminal; the POST request completes only after the approval/revision cycle finishes.
5. Generated reports and CSV files are saved outside the repository, by default in the operating system's temporary directory under `crewai_outputs`. Set `CREWAI_OUTPUT_DIR` to choose another output location.
6. The Gemini API key must be configured before the app starts. The repository intentionally does not contain `.env` or any API credentials.

## Submission contents

The repository root must contain exactly:

```text
app.py
requirements.txt
README.md
```
