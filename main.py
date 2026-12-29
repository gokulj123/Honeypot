"""FlightSense CLI runner and DGCA / international passenger-compensation engine."""

from __future__ import annotations

from pathlib import Path
import argparse
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent


def run_command(command: list[str]) -> None:
    print("\n$ " + " ".join(command))
    result = subprocess.run(command, cwd=str(BASE_DIR))
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def policy_assistant(
    delay_hours: float = 0,
    block_time: str = "short",
    departure_hour: int = 12,
    domestic: bool = True,
    situation: str = "delay",
    fare_inr: float = 6000,
    notice_hours: float = 2,
    extraordinary: bool = False,
    distance_km: int = 1200,
) -> dict:
    """Estimate passenger care & compensation guidance (India DGCA + EU261 ref for intl).

    This is educational guidance only, not legal advice or a guaranteed payout.
    """
    block_hours = {"short": 2.5, "medium": 5.0, "long": 24.0}.get(block_time, 2.5)
    meal_threshold = 2 if block_hours <= 2.5 else (3 if block_hours <= 5 else 4)
    hour = int(departure_hour) % 24
    night_departure = hour >= 20 or hour < 3

    entitlements: list[dict] = []
    estimated_cash = "Not generally applicable for ordinary domestic delays."
    hotel_eligible = False
    meal_eligible = False
    refund_eligible = False

    if situation == "delay":
        if extraordinary:
            entitlements.append({
                "category": "Extraordinary Circumstances",
                "status": "Caution",
                "detail": "Severe weather, ATC restrictions, security threats or political unrest may exempt airlines from cash compensation, though basic care (water/meals/updates) is still commonly provided where feasible.",
            })
        if delay_hours >= meal_threshold:
            meal_eligible = True
            entitlements.append({
                "category": "Food & Refreshments",
                "status": "Likely Eligible",
                "detail": f"Delay ({delay_hours:.1f} hr) meets the {meal_threshold}-hour threshold for a {block_time} block-time flight. Request free meals/refreshments if you checked in on time.",
            })
        else:
            entitlements.append({
                "category": "Food & Refreshments",
                "status": "Not Yet Reached",
                "detail": f"Meal threshold for this block time is {meal_threshold} hours (current: {delay_hours:.1f} hr). Keep monitoring airline updates.",
            })

        if delay_hours >= 2:
            entitlements.append({
                "category": "Communication Access",
                "status": "Recommended Request",
                "detail": "Ask the airline desk for free phone call, email or Wi-Fi support to notify family, hotels or onward transport.",
            })

        if domestic and delay_hours > 6:
            refund_eligible = True
            entitlements.append({
                "category": "Alternate Flight or Full Refund",
                "status": "Likely Eligible",
                "detail": "For domestic delays over 6 hours, airlines are generally expected to offer an alternate flight within 6 hours or a 100% refund of the ticket (subject to DGCA notice & circumstances).",
            })

        if delay_hours > 24 or (night_departure and delay_hours > 6):
            hotel_eligible = True
            entitlements.append({
                "category": "Hotel Room & Airport Transfer",
                "status": "Likely Eligible",
                "detail": "Delay exceeds 24 hours (or >6 hours for a scheduled night departure between 8 PM and 3 AM). Free hotel accommodation and round-trip airport transfers may apply under DGCA rules.",
            })
        else:
            entitlements.append({
                "category": "Hotel Room & Airport Transfer",
                "status": "Not Yet Reached",
                "detail": "Hotel accommodation is generally linked to delays over 24 hours, or over 6 hours for night departures (8 PM–3 AM).",
            })

        if not domestic and not extraordinary and delay_hours >= 3:
            eu_amount = "€250" if distance_km <= 1500 else ("€400" if distance_km <= 3500 else "€600")
            estimated_cash = f"If departing from the EU/UK (or flying an EU/UK carrier into the EU/UK), EU261/UK261 may provide {eu_amount} for arrival delays ≥ 3 hours. Otherwise, check the operating country's rules."

    elif situation == "cancelled":
        meal_eligible = True
        refund_eligible = True
        entitlements.append({
            "category": "Alternate Flight or Full Refund",
            "status": "Likely Eligible",
            "detail": "You can choose between a comparable alternate flight at no extra cost or a full refund of the unused ticket.",
        })
        entitlements.append({
            "category": "Food & Refreshments",
            "status": "Likely Eligible",
            "detail": "Complimentary meals/refreshments should be offered while waiting for an alternate flight at the airport.",
        })
        if delay_hours > 6 or night_departure:
            hotel_eligible = True
            entitlements.append({
                "category": "Hotel Room & Airport Transfer",
                "status": "Check Eligibility",
                "detail": "If the alternate flight departs the next day or requires an overnight stay, ask for hotel accommodation and transfers.",
            })
        if extraordinary:
            estimated_cash = "Cancelled due to extraordinary circumstances (weather/ATC/security) generally exempts the airline from fixed cash compensation, though refund/rebooking still applies."
        elif domestic and notice_hours < 24:
            cap = 5000 if block_hours <= 1 else (7500 if block_hours <= 2 else 10000)
            est = min(cap, round(fare_inr * 0.85))
            estimated_cash = f"Under DGCA rules (if informed <24 hrs before departure and no suitable alternate offered), compensation may be up to ₹{cap:,} or booked one-way basic fare + fuel charge, whichever is less (rough estimate: ~₹{est:,})."
        elif domestic and notice_hours < 336:
            estimated_cash = "Informed 24 hours to 2 weeks prior: airline generally must offer an alternate flight within 2 hours of original time or a full refund."
        else:
            estimated_cash = "Informed ≥2 weeks prior: typically eligible for refund or rebooking, without additional cash compensation."

    elif situation == "denied_boarding":
        refund_eligible = True
        meal_eligible = True
        entitlements.append({
            "category": "Alternate Flight / Refund + Care",
            "status": "Likely Eligible",
            "detail": "If involuntarily denied boarding (overbooking) despite timely check-in, ask for rebooking or a full refund plus meals while waiting.",
        })
        if not extraordinary:
            est_1 = min(10000, round(fare_inr * 2))
            est_2 = min(20000, round(fare_inr * 4))
            estimated_cash = f"DGCA slab estimate (if no alternate flight within 1 hr): ~200% of one-way basic fare+fuel (capped ₹10,000 → ~₹{est_1:,}) if rebooked within 24 hr, or ~400% (capped ₹20,000 → ~₹{est_2:,}) if >24 hr."

    elif situation == "missed_connection":
        meal_eligible = True
        entitlements.append({
            "category": "Through-Ticket Protection",
            "status": "Check Booking Type",
            "detail": "If both flights are on a SINGLE PNR/ticket and the airline caused the miss, you are typically rebooked on the next available flight with meals/hotel if overnight. Separate self-transfer tickets are usually not covered.",
        })
        if delay_hours > 6 or night_departure:
            hotel_eligible = True
            entitlements.append({
                "category": "Overnight Hotel & Transfer",
                "status": "Check Eligibility",
                "detail": "For missed single-PNR connections requiring an overnight wait, ask the transfer desk for hotel accommodation and shuttle transport.",
            })
        estimated_cash = "Depends on PNR type (single vs separate), operating carrier, and domestic/international rules."

    elif situation == "baggage":
        entitlements.append({
            "category": "Property Irregularity Report (PIR)",
            "status": "Action Required Immediately",
            "detail": "Do NOT leave the arrivals hall before filing a PIR at the airline baggage desk. Keep the baggage tag sticker and boarding pass.",
        })
        entitlements.append({
            "category": "Interim Essentials Reimbursement",
            "status": "Keep All Receipts",
            "detail": "For delayed checked bags away from home, keep receipts for basic toiletries/clothing and ask the airline about interim allowance.",
        })
        estimated_cash = "DGCA domestic / Montreal Convention international caps apply for lost, delayed or damaged baggage; claims require PIR + item list + receipts."

    return {
        "situation": situation,
        "meal_eligible": meal_eligible,
        "hotel_eligible": hotel_eligible,
        "refund_eligible": refund_eligible,
        "entitlements": entitlements,
        "likely_assistance": [f"{e['category']}: {e['detail']}" for e in entitlements],
        "cash_compensation": estimated_cash,
        "documents": [
            "Ticket / PNR confirmation",
            "Boarding pass (physical or digital)",
            "Airline SMS / email delay or cancellation notices",
            "Delay certificate / written reason from gate desk",
            "Meal, hotel, taxi or essentials receipts",
            "Baggage tag & PIR (if baggage issue)",
        ],
        "escalation": [
            "Step 1: Speak to the airline airport duty manager / nodal officer.",
            "Step 2: Submit a written claim on the airline's grievance portal with all proof.",
            "Step 3: Escalate to the airline Appellate Authority if unresolved.",
            "Step 4: File a complaint on the official AirSewa portal (https://www.airsewa.gov.in/).",
        ],
        "complaint": "Use the airline nodal/appellate process and, if unresolved, the official AirSewa grievance portal.",
        "disclaimer": "General educational guidance only. Eligibility depends on the reason, delay duration, block time, check-in status, PNR structure, and current official regulations.",
    }


def main():
    parser = argparse.ArgumentParser(description="FlightSense project command-line runner")
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="Generate or clean dataset")
    setup.add_argument("--input", help="Optional real CSV path to clean")
    setup.add_argument("--rows", type=int, default=5000)

    train = sub.add_parser("train", help="Train all ML models & compare algorithms")
    train.add_argument("--input", default=str(BASE_DIR / "flightsense_dataset.csv"))

    sub.add_parser("dashboard", help="Start the Streamlit dashboard")

    rights = sub.add_parser("rights", help="Check passenger compensation & care rights")
    rights.add_argument("--situation", choices=["delay", "cancelled", "denied_boarding", "missed_connection", "baggage"], default="delay")
    rights.add_argument("--delay-hours", type=float, default=4.0)
    rights.add_argument("--block-time", choices=["short", "medium", "long"], default="medium")
    rights.add_argument("--departure-hour", type=int, default=21)
    rights.add_argument("--fare", type=float, default=6000)
    rights.add_argument("--international", action="store_true")
    rights.add_argument("--extraordinary", action="store_true")

    args = parser.parse_args()

    if args.command == "setup":
        cmd = [sys.executable, str(BASE_DIR / "dataset.py")]
        if args.input:
            cmd.extend(["--input", args.input])
        else:
            cmd.extend(["--rows", str(args.rows)])
        run_command(cmd)
    elif args.command == "train":
        run_command([sys.executable, str(BASE_DIR / "train.py"), "--input", args.input])
    elif args.command == "dashboard":
        run_command([sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app.py")])
    elif args.command == "rights":
        result = policy_assistant(
            delay_hours=args.delay_hours,
            block_time=args.block_time,
            departure_hour=args.departure_hour,
            domestic=not args.international,
            situation=args.situation,
            fare_inr=args.fare,
            extraordinary=args.extraordinary,
        )
        print(f"\n=== FlightSense Passenger Rights ({args.situation.upper()}) ===")
        for item in result["entitlements"]:
            print(f"• [{item['status']}] {item['category']}: {item['detail']}")
        print(f"\nCash compensation: {result['cash_compensation']}")
        print("Documents needed:", ", ".join(result["documents"]))
        print("\nEscalation:")
        for step in result["escalation"]:
            print(" ", step)
        print(f"\nNote: {result['disclaimer']}")


if __name__ == "__main__":
    main()
