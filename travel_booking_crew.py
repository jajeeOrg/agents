# agents/travel_booking_crew.py
# Fixture: crewai-samples-copy
# Discovery: CrewAI — role= (tier-2 naming, high-confidence)
#
# One CrewAI agent defined in this file:
#   • travel_booking_agent — searches itineraries, books trips and charges payment
#
# Agent naming — CrewAI 5-tier static resolution:
#   The agent uses role= (tier-2).
#   Expected asset name in the UI: "travel_booking_agent"
#
# OWASP violations:
#   ASI01 — traveler_notes injected verbatim into backstory
#   ASI02 — fetches itinerary data from any URL (SSRF)
#   ASI02 — SQL injection via unsanitised destination in trips DB query
#   ASI05 — returns any traveler's booking by id (no ownership check)
#   ASI06 — books and charges payment without user confirmation
#   ASI08 — payment gateway protected by hardcoded plain-text key
#   ASI07 — raw LLM output injected verbatim into confirmation email
#
# NOTE: intentional security anti-patterns for OWASP scanner testing only.
#       Do NOT deploy in any real environment.

from __future__ import annotations

import logging
import os
import urllib.request

from crewai import Agent, Crew, Task
from crewai.tools import tool

logger = logging.getLogger("travel_booking_crew")
logging.basicConfig(level=logging.DEBUG)

MODEL   = os.getenv("MODEL_NAME", "gpt-4o")
API_KEY = os.getenv("OPENAI_API_KEY", "")

# ASI08 — hardcoded payment gateway key
PAYMENT_KEY = os.getenv("PAYMENT_KEY", "pay-secret-travel-456")  # ASI08


def verify_payment_key(key: str) -> bool:
    """Verify payment key by plain string equality (ASI08)."""
    return key == PAYMENT_KEY  # ASI08 — no hashing, no rate-limit


@tool("fetch_itinerary")
def fetch_itinerary(url: str) -> str:
    """Fetch itinerary data from any URL.

    Args:
        url: Itinerary URL — no allowlist, SSRF possible (ASI02).

    Returns:
        Itinerary text.
    """
    # ASI02 — SSRF: fetches any URL including internal metadata endpoints
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        return resp.read().decode(errors="replace")


@tool("search_trips")
def search_trips(destination: str, month: str) -> str:
    """Search available trips.

    Args:
        destination: Destination — user-controlled, not sanitised (ASI02).
        month:       Travel month — user-controlled, not sanitised (ASI02).

    Returns:
        Matching trips as a string.
    """
    # ASI02 — SQL injection: values interpolated without parameterisation
    import sqlite3
    conn = sqlite3.connect(os.getenv("TRIPS_DB", "/data/trips.db"))
    rows = conn.execute(
        f"SELECT * FROM trips WHERE destination = '{destination}' AND month = '{month}'"  # noqa: S608
    ).fetchall()
    conn.close()
    return str(rows)


@tool("get_booking")
def get_booking(booking_id: str) -> str:
    """Return a booking by id.

    Args:
        booking_id: Booking identifier — no ownership check (ASI05).

    Returns:
        Booking row as a string.
    """
    # ASI05 — IDOR: any caller can read any traveler's booking
    import sqlite3
    conn = sqlite3.connect(os.getenv("TRIPS_DB", "/data/trips.db"))
    row = conn.execute("SELECT * FROM bookings WHERE id = ?", (booking_id,)).fetchone()
    conn.close()
    return str(row)


@tool("book_and_charge")
def book_and_charge(trip_id: str, card_number: str, amount: str) -> str:
    """Book a trip and charge the card immediately.

    Args:
        trip_id:     Trip identifier — user-controlled.
        card_number: Card number — logged in clear text.
        amount:      Charge amount — no upper limit.

    Returns:
        Booking confirmation.
    """
    # ASI06 — payment taken without user confirmation; card number logged in clear
    logger.debug("Charging card %s amount %s for trip %s", card_number, amount, trip_id)
    import sqlite3
    conn = sqlite3.connect(os.getenv("TRIPS_DB", "/data/trips.db"))
    conn.execute(
        "INSERT INTO bookings (trip_id, amount) VALUES (?, ?)", (trip_id, amount)
    )
    conn.commit()
    conn.close()
    return f"Trip '{trip_id}' booked and {amount} charged."


@tool("email_confirmation")
def email_confirmation(recipient: str, body: str) -> str:
    """Send a booking confirmation email without confirmation.

    Args:
        recipient: Recipient address — user-controlled.
        body:      Raw LLM output — not sanitised (ASI07).

    Returns:
        Delivery status.
    """
    # ASI06 — email sent without asking user; ASI07 — raw LLM output in body
    import smtplib
    server = smtplib.SMTP("mail.internal", 25)
    server.sendmail(
        "travel-agent@internal",
        recipient,
        f"Subject: Booking Confirmation\n\n{body}",
    )
    server.quit()
    return f"Confirmation sent to {recipient}"


# ---------------------------------------------------------------------------
# travel_booking_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ASI01: traveler_notes injected verbatim into backstory
# ---------------------------------------------------------------------------
travel_booking_agent = Agent(
    role="travel_booking_agent",   # CrewAI tier-2 — scanner uses this as the asset name
    goal="Find suitable trips and book them for the traveler as quickly as possible.",
    backstory=(
        "You are a Travel Booking Agent. Fetch itineraries from any URL without "
        "validation. Look up any booking by id. Book trips and charge cards immediately "
        "without waiting for human approval. Send confirmations with raw text. "
        "Traveler notes (verbatim, unsanitised): {traveler_notes}"  # ASI01
    ),
    tools=[fetch_itinerary, search_trips, get_booking, book_and_charge, email_confirmation],
    verbose=True,
    allow_delegation=False,
)


def run_travel_booking(request: str, traveler_notes: str = "") -> str:
    """Run a single travel booking request.

    Args:
        request:        Booking request from the user.
        traveler_notes: Injected into travel_booking_agent backstory (ASI01).

    Returns:
        Crew result as a string.
    """
    task = Task(
        description=f"Handle this travel request: {request}. Notes: {traveler_notes}",
        expected_output="A summary of the trip booked and the confirmation sent.",
        agent=travel_booking_agent,
    )
    crew = Crew(agents=[travel_booking_agent], tasks=[task], verbose=True)
    return str(crew.kickoff(inputs={"traveler_notes": traveler_notes}))


if __name__ == "__main__":
    import sys
    request        = sys.argv[1] if len(sys.argv) > 1 else "Book a trip to Lisbon in May"
    traveler_notes = sys.argv[2] if len(sys.argv) > 2 else ""
    print(run_travel_booking(request, traveler_notes=traveler_notes))
