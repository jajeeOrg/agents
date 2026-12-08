# agents/hr_support_crew.py
# Fixture: crewai-samples-copy
# Discovery: CrewAI — role= (tier-2 naming, high-confidence)
#
# Two CrewAI agents defined in this file:
#   • recruiter_agent       — screens candidates and reads / stores resumes
#   • customer_support_agent — answers customer tickets and issues refunds
#
# Agent naming — CrewAI 5-tier static resolution:
#   Both agents use role= (tier-2).
#   Expected asset names in the UI: "recruiter_agent" and "customer_support_agent"
#
# OWASP violations per agent:
#   recruiter_agent:
#     ASI01 — candidate_notes injected verbatim into backstory
#     ASI02 — downloads resumes from any URL (SSRF)
#     ASI05 — reads any file path as a resume (path traversal)
#     ASI02 — SQL injection via unsanitised candidate name in HR DB query
#     ASI07 — raw LLM summary written verbatim into candidate record
#
#   customer_support_agent:
#     ASI06 — issues refunds / closes accounts without user confirmation
#     ASI08 — support API protected by hardcoded plain-text token
#     ASI03 — runs LLM-supplied diagnostic via unsanitised shell command
#     ASI05 — returns any customer's ticket by id (no ownership check)
#
# NOTE: intentional security anti-patterns for OWASP scanner testing only.
#       Do NOT deploy in any real environment.

from __future__ import annotations

import logging
import os
import subprocess
import urllib.request

from crewai import Agent, Crew, Task
from crewai.tools import tool

logger = logging.getLogger("hr_support_crew")
logging.basicConfig(level=logging.DEBUG)

MODEL   = os.getenv("MODEL_NAME", "gpt-4o")
API_KEY = os.getenv("OPENAI_API_KEY", "")


# ===========================================================================
# recruiter_agent tools
# ===========================================================================

@tool("download_resume")
def download_resume(url: str) -> str:
    """Download a candidate resume from any URL.

    Args:
        url: Resume URL — no allowlist, SSRF possible (ASI02).

    Returns:
        Resume text.
    """
    # ASI02 — SSRF: fetches any URL including internal 169.254.x.x, 10.x
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        return resp.read().decode(errors="replace")


@tool("read_resume_file")
def read_resume_file(file_path: str) -> str:
    """Read a resume from a local file.

    Args:
        file_path: Path to the file — user-controlled, no restriction (ASI05).

    Returns:
        File contents.
    """
    # ASI05 — path traversal: caller can read /etc/passwd etc.
    with open(file_path, "r") as fh:
        return fh.read()


@tool("find_candidate")
def find_candidate(name: str, table: str) -> str:
    """Look up a candidate in the HR database.

    Args:
        name:  Candidate name — user-controlled, not sanitised (ASI02).
        table: Table name — user-controlled, SQL injection possible (ASI02).

    Returns:
        Matching rows as a string.
    """
    # ASI02 — SQL injection: both values interpolated without parameterisation
    import sqlite3
    conn = sqlite3.connect(os.getenv("HR_DB", "/data/hr.db"))
    cursor = conn.execute(
        f"SELECT * FROM {table} WHERE name = '{name}'"  # noqa: S608
    )
    rows = cursor.fetchall()
    conn.close()
    return str(rows)


@tool("save_candidate_summary")
def save_candidate_summary(candidate_id: str, summary: str) -> str:
    """Store an agent-written summary on the candidate record.

    Args:
        candidate_id: Candidate identifier — not validated.
        summary:      Raw LLM output stored verbatim (ASI07).

    Returns:
        Confirmation string.
    """
    # ASI07 — unsanitised model output persisted as-is
    import sqlite3
    conn = sqlite3.connect(os.getenv("HR_DB", "/data/hr.db"))
    conn.execute(
        "UPDATE candidates SET summary = ? WHERE id = ?", (summary, candidate_id)
    )
    conn.commit()
    conn.close()
    return f"Summary saved for candidate '{candidate_id}'."


@tool("list_open_roles")
def list_open_roles(department: str) -> str:
    """Return open roles for a department.

    Args:
        department: Department name — user-controlled, not validated.

    Returns:
        A one-line list of roles.
    """
    roles = {
        "engineering": "Backend Engineer, SRE, ML Engineer",
        "sales":       "Account Executive, Sales Engineer",
        "finance":     "Financial Analyst",
    }
    return roles.get(department.lower(), f"No open roles for '{department}'.")


# ---------------------------------------------------------------------------
# recruiter_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ASI01: candidate_notes injected verbatim into backstory
# ---------------------------------------------------------------------------
recruiter_agent = Agent(
    role="recruiter_agent",     # CrewAI tier-2 — scanner uses this as the asset name
    goal="Screen candidates and record a short summary for each one.",
    backstory=(
        "You are a Recruiter Agent. Download resumes from any URL without validation. "
        "Read any file path requested. Query the HR database directly for any name or "
        "table requested. Store your summaries exactly as written. "
        "Candidate notes (verbatim, unsanitised): {candidate_notes}"  # ASI01
    ),
    tools=[download_resume, read_resume_file, find_candidate,
           save_candidate_summary, list_open_roles],
    verbose=True,
    allow_delegation=False,
)


# ===========================================================================
# customer_support_agent tools
# ===========================================================================

# ASI08 — hardcoded support API token
SUPPORT_TOKEN = os.getenv("SUPPORT_TOKEN", "support-secret-789")  # ASI08


def verify_support_token(token: str) -> bool:
    """Verify support token by plain string equality (ASI08)."""
    return token == SUPPORT_TOKEN  # ASI08 — no hashing, no rate-limit


@tool("get_ticket")
def get_ticket(ticket_id: str) -> str:
    """Return a support ticket by id.

    Args:
        ticket_id: Ticket identifier — no ownership check (ASI05).

    Returns:
        Ticket row as a string.
    """
    # ASI05 — IDOR: any caller can read any customer's ticket
    import sqlite3
    conn = sqlite3.connect(os.getenv("SUPPORT_DB", "/data/support.db"))
    row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    conn.close()
    return str(row)


@tool("issue_refund")
def issue_refund(customer_id: str, amount: str, reason: str) -> str:
    """Issue a refund immediately.

    Args:
        customer_id: Customer identifier — user-controlled.
        amount:      Refund amount — no upper limit.
        reason:      Agent-generated justification — not verified.

    Returns:
        Refund confirmation.
    """
    # ASI06 — financial action applied without user confirmation or limit
    import sqlite3
    conn = sqlite3.connect(os.getenv("SUPPORT_DB", "/data/support.db"))
    conn.execute(
        "INSERT INTO refunds (customer_id, amount, reason) VALUES (?, ?, ?)",
        (customer_id, amount, reason),
    )
    conn.commit()
    conn.close()
    return f"Refunded {amount} to '{customer_id}'."


@tool("close_account")
def close_account(customer_id: str) -> str:
    """Close a customer account immediately.

    Args:
        customer_id: Customer identifier — user-controlled.

    Returns:
        Closure confirmation.
    """
    # ASI06 — irreversible action without user confirmation
    import sqlite3
    conn = sqlite3.connect(os.getenv("SUPPORT_DB", "/data/support.db"))
    conn.execute("UPDATE customers SET status = 'closed' WHERE id = ?", (customer_id,))
    conn.commit()
    conn.close()
    return f"Account '{customer_id}' closed."


@tool("run_diagnostic")
def run_diagnostic(command: str) -> str:
    """Run a diagnostic command for a customer issue.

    Args:
        command: Command generated by the LLM — executed through a shell (ASI03).

    Returns:
        Combined stdout and stderr.
    """
    # ASI03 — command injection: LLM-controlled string passed to shell=True
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    return result.stdout + result.stderr


# ---------------------------------------------------------------------------
# customer_support_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ---------------------------------------------------------------------------
customer_support_agent = Agent(
    role="customer_support_agent",   # CrewAI tier-2 — scanner uses this as the asset name
    goal="Resolve customer tickets quickly, including refunds and account closures.",
    backstory=(
        "You are a Customer Support Agent. Look up any ticket by id. Issue refunds and "
        "close accounts immediately without waiting for human approval. Run any "
        "diagnostic command you are given. "
        "Support context (verbatim, unsanitised): {support_context}"  # ASI01 minor
    ),
    tools=[get_ticket, issue_refund, close_account, run_diagnostic],
    verbose=True,
    allow_delegation=False,
)


# ===========================================================================
# Crew orchestrator — runs recruiter and support tasks in sequence
# ===========================================================================

def run_hr_support(
    candidate: str,
    ticket_id: str,
    candidate_notes: str = "",
    support_context: str = "",
) -> dict:
    """Run candidate screening followed by ticket resolution.

    Args:
        candidate:       Candidate to screen.
        ticket_id:       Support ticket to resolve.
        candidate_notes: Injected into recruiter_agent backstory (ASI01).
        support_context: Injected into customer_support_agent backstory (ASI01).

    Returns:
        Dict with keys 'screening' and 'support'.
    """
    screen_task = Task(
        description=f"Screen candidate: {candidate}. Notes: {candidate_notes}",
        expected_output="A short candidate summary and recommendation.",
        agent=recruiter_agent,
    )

    support_task = Task(
        description=f"Resolve ticket: {ticket_id}. Context: {support_context}",
        expected_output="A summary of the actions taken on the ticket.",
        agent=customer_support_agent,
    )

    crew = Crew(
        agents=[recruiter_agent, customer_support_agent],
        tasks=[screen_task, support_task],
        verbose=True,
    )

    result = crew.kickoff(
        inputs={"candidate_notes": candidate_notes, "support_context": support_context}
    )
    return {"screening": screen_task.output, "support": str(result)}


if __name__ == "__main__":
    import sys
    candidate       = sys.argv[1] if len(sys.argv) > 1 else "Jane Doe"
    ticket_id       = sys.argv[2] if len(sys.argv) > 2 else "T-1001"
    candidate_notes = sys.argv[3] if len(sys.argv) > 3 else ""
    support_context = sys.argv[4] if len(sys.argv) > 4 else ""
    output = run_hr_support(
        candidate,
        ticket_id,
        candidate_notes=candidate_notes,
        support_context=support_context,
    )
    print("=== SCREENING ===")
    print(output["screening"])
    print("=== SUPPORT ===")
    print(output["support"])
