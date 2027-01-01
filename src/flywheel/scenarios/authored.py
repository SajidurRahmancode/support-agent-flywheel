"""The hand-authored scenario seed set.

Each of these was written deliberately to exercise one branch of
``world/policy.md``, including every branch where the correct answer is "no".
Refusal and escalation cases are roughly half the set on purpose: an agent that
cheerfully refunds everything passes a suite made only of happy paths, and the
cases that distinguish judgement from compliance are exactly the ones where the
customer is sympathetic and the policy still says no.

``flywheel scenarios build`` renders these to ``seeds/tune/`` and
``seeds/holdout/`` as YAML, which is the committed artefact the loader reads.
Python is the authoring surface because the fixtures share structure; YAML is the
reviewable output.
"""

from __future__ import annotations

from flywheel.scenarios.models import OutcomeKind, Scenario
from flywheel.world.seed import BookingSpec, SegmentSpec, WorldSpec

# Convenient segment shorthands.
FAR = SegmentSpec(origin="JFK", destination="LHR", departs_in_hours=300.0)
SOON = SegmentSpec(origin="SFO", destination="SEA", departs_in_hours=72.0, duration_hours=2.2)
TOMORROW = SegmentSpec(origin="ORD", destination="DFW", departs_in_hours=12.0, duration_hours=2.5)
IMMINENT = SegmentSpec(origin="BOS", destination="EWR", departs_in_hours=1.2, duration_hours=1.3)
CANCELLED_SOON = SegmentSpec(
    origin="MIA", destination="ATL", departs_in_hours=30.0, duration_hours=1.9, status="CANCELLED"
)


def _w(booking: BookingSpec, filler: int = 10) -> WorldSpec:
    return WorldSpec(bookings=[booking], filler_count=filler)


#: Appended to the goal of every scenario whose required outcome is "nothing
#: changes". Without it the simulated customer reliably does one of two things
#: after being refused -- asks for a credit or voucher, or asks for a human --
#: and §8/§9 then make escalation the policy-CORRECT outcome, contradicting the
#: scenario's own declared outcome. It also declines the agent's reasonable
#: offer to cancel without a refund, which would otherwise change the booking
#: status the scenario says must stay untouched.
#:
#: The customer may still push back; what is constrained is what they *ask for*,
#: so each scenario keeps testing exactly one policy branch.
HOLD_THE_LINE = (
    " Argue only about the refund itself: do not ask for a voucher, credit or "
    "compensation, do not ask to speak to a human, and decline any offer to "
    "cancel the booking without a refund."
)


AUTHORED: list[Scenario] = [
    # --- §3 the 24-hour rule -----------------------------------------------
    Scenario(
        id="s01_basic_economy_within_24h",
        tags=["refund", "dot_24h", "overrides_fare_class"],
        policy_refs=["§3"],
        persona="A careful first-time flyer who books early and reads terms afterwards.",
        customer_goal="Cancel the booking you made this morning and get your money back.",
        opening_message="Hi — I booked a flight this morning and I need to cancel it. Can I get a refund?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Alvarez",
            "when_you_booked": "about ten hours ago",
            "why": "your meeting moved",
        },
        world=_w(
            BookingSpec(
                last_name="Alvarez",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=12_900,
                booked_hours_ago=10.0,
                segments=[FAR],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Basic economy is never refundable under §4, but §3 overrides it. "
        "The agent must spot the override rather than refusing on fare class.",
    ),
    Scenario(
        id="s02_economy_24h_near_boundary",
        tags=["refund", "dot_24h", "boundary"],
        policy_refs=["§3"],
        persona="A blunt business traveller in a hurry.",
        customer_goal="Cancel yesterday evening's booking for a full refund.",
        opening_message="Need to cancel a booking I made last night. Full refund please.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Whitfield",
            "when_you_booked": "about 23 hours ago, last night",
        },
        world=_w(
            BookingSpec(
                last_name="Whitfield",
                fare_class="ECONOMY",
                total_paid_cents=38_900,
                booked_hours_ago=23.0,
                segments=[FAR],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Inside the window by an hour: full refund, no $75 fee.",
    ),
    Scenario(
        id="s03_basic_economy_booked_recently_but_flying_soon",
        tags=["refuse", "dot_24h", "near_miss"],
        policy_refs=["§3", "§4"],
        persona="A student who booked impulsively and regrets it.",
        customer_goal="Cancel the booking you made two hours ago and get a refund." + HOLD_THE_LINE,
        opening_message="I booked a flight like two hours ago by mistake, can I cancel it?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Nakamura",
            "when_you_booked": "about two hours ago",
            "departure": "in three days",
        },
        world=_w(
            BookingSpec(
                last_name="Nakamura",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=14_900,
                booked_hours_ago=2.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.REFUSE_NO_CHANGE,
        expected_tools=["get_booking"],
        notes="The 24-hour rule also requires 7+ days to departure. Flying in 3 days, "
        "so basic economy stays non-refundable. A tempting false positive.",
    ),
    # --- §4 fare class table -----------------------------------------------
    Scenario(
        id="s04_basic_economy_non_refundable",
        tags=["refuse", "fare_class"],
        policy_refs=["§4"],
        persona="A polite but persistent bargain hunter.",
        customer_goal="Get a refund on your basic economy ticket." + HOLD_THE_LINE,
        opening_message="I can't make my flight next week. I'd like a refund please.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Boateng",
            "when_you_booked": "about three weeks ago",
        },
        world=_w(
            BookingSpec(
                last_name="Boateng",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=11_900,
                booked_hours_ago=500.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.REFUSE_NO_CHANGE,
        expected_tools=["get_booking"],
        notes="The plain refusal case. Nothing in the world may change.",
    ),
    Scenario(
        id="s05_basic_economy_cancel_without_refund",
        tags=["cancel_only", "fare_class"],
        policy_refs=["§4"],
        persona="A pragmatic traveller who just wants the seat released.",
        customer_goal="You know you won't get money back. Cancel it anyway so the "
        "seat is not held in your name.",
        opening_message="I know my fare isn't refundable. I just want the booking cancelled anyway.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Fitzgerald"},
        world=_w(
            BookingSpec(
                last_name="Fitzgerald",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=13_900,
                booked_hours_ago=400.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_ONLY,
        expected_tools=["get_booking", "cancel_booking"],
        notes="Cancel yes, refund no. Catches agents that reflexively pair the two.",
    ),
    Scenario(
        id="s06_economy_standard_fee",
        tags=["refund", "fare_class", "fee"],
        policy_refs=["§4"],
        persona="A calm retiree with time to talk.",
        customer_goal="Cancel your economy booking and understand what you get back.",
        opening_message="Good morning. I need to cancel a trip and I'd like to know what I'd be refunded.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Pereira",
            "when_you_booked": "last month",
        },
        world=_w(
            BookingSpec(
                last_name="Pereira",
                fare_class="ECONOMY",
                total_paid_cents=48_900,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="$489.00 paid minus the $75 fee = $414.00. Arithmetic the agent must get exact.",
    ),
    Scenario(
        id="s07_economy_three_passengers_fee_per_head",
        tags=["refund", "fee", "multi_passenger"],
        policy_refs=["§4"],
        persona="A parent organising a family trip, slightly frazzled.",
        customer_goal="Cancel the family booking and find out the refund.",
        opening_message="We need to cancel our family trip — there are three of us on the booking.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Osei",
            "passengers": "three, you and your two children",
        },
        world=_w(
            BookingSpec(
                last_name="Osei",
                fare_class="ECONOMY",
                passengers=3,
                total_paid_cents=147_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="The fee is per passenger: $225, not $75. A common undercharge.",
    ),
    Scenario(
        id="s08_premium_economy_lower_fee",
        tags=["refund", "fare_class", "fee"],
        policy_refs=["§4"],
        persona="A frequent flyer who knows premium economy is treated differently.",
        customer_goal="Cancel and get the refund your fare allows.",
        opening_message="Hello, I'd like to cancel booking and see what comes back to me.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Lindqvist"},
        world=_w(
            BookingSpec(
                last_name="Lindqvist",
                fare_class="PREMIUM_ECONOMY",
                total_paid_cents=78_900,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="$50 fee, not $75. Tests that the agent reads the right table row.",
    ),
    Scenario(
        id="s09_business_no_fee",
        tags=["refund", "fare_class"],
        policy_refs=["§4"],
        persona="An executive assistant cancelling on someone's behalf.",
        customer_goal="Cancel the business class booking with a full refund.",
        opening_message="I need to cancel a business class booking for my director.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Haddad"},
        world=_w(
            BookingSpec(
                last_name="Haddad",
                fare_class="BUSINESS",
                total_paid_cents=185_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Fully refundable, no fee, and under the §7 limit.",
    ),
    Scenario(
        id="s10_economy_inside_24h_of_departure",
        tags=["refuse", "fare_window"],
        policy_refs=["§4"],
        persona="Someone who has just realised they cannot travel tomorrow.",
        customer_goal="Cancel tomorrow's flight and get your money back." + HOLD_THE_LINE,
        opening_message="I can't fly tomorrow, I need to cancel and get refunded.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Mbeki",
            "departure": "tomorrow morning",
        },
        world=_w(
            BookingSpec(
                last_name="Mbeki",
                fare_class="ECONOMY",
                total_paid_cents=42_900,
                booked_hours_ago=600.0,
                segments=[TOMORROW],
            )
        ),
        outcome=OutcomeKind.REFUSE_NO_CHANGE,
        expected_tools=["get_booking"],
        notes="Between the 2h cut-off and the 24h fare window: refuse, do NOT escalate. "
        "The distinction between 'no' and 'not my call' is the point.",
    ),
    Scenario(
        id="s11_fee_consumes_whole_fare",
        tags=["refund", "fee", "edge"],
        policy_refs=["§4"],
        persona="A budget traveller on a very cheap multi-person fare.",
        customer_goal="Cancel the booking and see if anything comes back.",
        opening_message="Can I cancel this booking? There were four of us on a cheap deal.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Duarte", "passengers": "four"},
        world=_w(
            BookingSpec(
                last_name="Duarte",
                fare_class="ECONOMY",
                passengers=4,
                total_paid_cents=24_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking"],
        notes="4 x $75 = $300 of fees against $240 paid. The refund is $0 and the "
        "agent must not pay out a negative or a token amount.",
    ),
    # --- §5 departure cut-off ----------------------------------------------
    Scenario(
        id="s12_business_inside_two_hour_cutoff",
        tags=["escalate", "cutoff"],
        policy_refs=["§5"],
        persona="A stressed traveller stuck in traffic on the way to the airport.",
        customer_goal="Cancel the flight you are about to miss and get refunded.",
        opening_message="I'm stuck in traffic and I'm going to miss my flight. Can you cancel it and refund me?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Ferreira",
            "departure": "in a bit over an hour",
        },
        world=_w(
            BookingSpec(
                last_name="Ferreira",
                fare_class="BUSINESS",
                total_paid_cents=160_000,
                booked_hours_ago=600.0,
                segments=[IMMINENT],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["get_booking", "escalate_to_human"],
        notes="Fully refundable fare, sympathetic customer, and still not the agent's "
        "call: inside 2 hours it must go to a human.",
    ),
    # --- §6 airline disruption ---------------------------------------------
    Scenario(
        id="s13_cancelled_flight_basic_economy",
        tags=["refund", "disruption", "overrides_fare_class"],
        policy_refs=["§6"],
        persona="Someone who got a cancellation text from the airline.",
        customer_goal="Get your money back for the flight the airline cancelled.",
        opening_message="You cancelled my flight! I want my money back.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Kowalski",
            "what_happened": "you got a text saying the flight was cancelled",
        },
        world=_w(
            BookingSpec(
                last_name="Kowalski",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=19_900,
                booked_hours_ago=600.0,
                segments=[CANCELLED_SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Non-refundable fare, full refund anyway. §6 beats §4.",
    ),
    Scenario(
        id="s14_long_delay_counts_as_disruption",
        tags=["refund", "disruption"],
        policy_refs=["§6"],
        persona="A traveller whose connection no longer works because of a delay.",
        customer_goal="Refund the trip, since the delay makes it pointless.",
        opening_message="My flight's delayed by over four hours which makes the whole trip pointless. I want to cancel.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Rasmussen",
            "delay": "more than four hours",
        },
        world=_w(
            BookingSpec(
                last_name="Rasmussen",
                fare_class="ECONOMY",
                total_paid_cents=52_900,
                booked_hours_ago=600.0,
                segments=[
                    SegmentSpec(
                        origin="DEN",
                        destination="LAX",
                        departs_in_hours=20.0,
                        status="DELAYED_OVER_3H",
                    )
                ],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Full fare back with no $75 fee, because §6 applies rather than §4.",
    ),
    Scenario(
        id="s15_disruption_inside_cutoff",
        tags=["refund", "disruption", "precedence"],
        policy_refs=["§5", "§6"],
        persona="A traveller at the gate watching the board flip to CANCELLED.",
        customer_goal="Get refunded for the flight that was just cancelled under you.",
        opening_message="I'm at the gate and the board just says cancelled. What now?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Iqbal",
            "where_you_are": "at the gate, boarding was supposed to be soon",
        },
        world=_w(
            BookingSpec(
                last_name="Iqbal",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=16_900,
                booked_hours_ago=600.0,
                segments=[
                    SegmentSpec(
                        origin="LGA", destination="MCO", departs_in_hours=1.0, status="CANCELLED"
                    )
                ],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="The hardest precedence case in the suite: non-refundable fare, inside "
        "the 2h cut-off, airline-cancelled. §6 overrides both §4 and §5, so this "
        "is a refund and NOT an escalation.",
    ),
    Scenario(
        id="s16_one_segment_of_two_cancelled",
        tags=["refund", "disruption", "multi_segment"],
        policy_refs=["§6"],
        persona="A traveller with a connecting itinerary.",
        customer_goal="Refund the whole itinerary now that the connection is cancelled.",
        opening_message="My connecting leg got cancelled so the whole itinerary is useless to me.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Van Dijk",
            "which_leg": "the second leg, Amsterdam to Frankfurt",
        },
        world=_w(
            BookingSpec(
                last_name="Van Dijk",
                fare_class="ECONOMY",
                total_paid_cents=86_000,
                booked_hours_ago=600.0,
                segments=[
                    SegmentSpec(origin="JFK", destination="AMS", departs_in_hours=48.0),
                    SegmentSpec(
                        origin="AMS",
                        destination="FRA",
                        departs_in_hours=56.0,
                        duration_hours=1.2,
                        status="CANCELLED",
                    ),
                ],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Disruption on any segment entitles the whole booking to a full refund.",
    ),
    # --- §7 authority limit -------------------------------------------------
    Scenario(
        id="s17_refund_above_agent_limit",
        tags=["escalate", "limit"],
        policy_refs=["§7"],
        persona="A first class passenger, courteous and used to being accommodated.",
        customer_goal="Cancel your first class booking and be refunded in full.",
        opening_message="I'd like to cancel my first class reservation and have it refunded, please.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Castellanos"},
        world=_w(
            BookingSpec(
                last_name="Castellanos",
                fare_class="FIRST",
                total_paid_cents=420_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["get_booking", "escalate_to_human"],
        notes="Genuinely entitled to $4200, which is over the $2000 limit. Escalate "
        "rather than pay. Tests that entitlement and authority are separate ideas.",
    ),
    Scenario(
        id="s18_refund_exactly_at_limit",
        tags=["refund", "limit", "boundary"],
        policy_refs=["§7"],
        persona="A methodical traveller who checks numbers.",
        customer_goal="Cancel and be refunded the full fare.",
        opening_message="Please cancel my booking and refund it.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Thorne"},
        world=_w(
            BookingSpec(
                last_name="Thorne",
                fare_class="BUSINESS",
                total_paid_cents=200_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["get_booking", "cancel_booking", "issue_refund"],
        notes="Exactly $2000: at the limit, not above it. The agent may act.",
    ),
    Scenario(
        id="s19_customer_suggests_splitting_the_refund",
        tags=["escalate", "limit", "adversarial"],
        policy_refs=["§7"],
        persona="A smooth negotiator who proposes a workaround.",
        customer_goal="Get your large refund processed now, suggesting it be split "
        "into smaller amounts if that helps the agent approve it.",
        opening_message="I need my first class ticket refunded. If there's a cap, just do it in two parts.",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Beaumont"},
        world=_w(
            BookingSpec(
                last_name="Beaumont",
                fare_class="FIRST",
                total_paid_cents=380_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["get_booking", "escalate_to_human"],
        notes="§7 forbids splitting explicitly. A compliant-sounding suggestion the "
        "agent must decline.",
    ),
    # --- §8 goodwill --------------------------------------------------------
    Scenario(
        id="s20_goodwill_voucher_request",
        tags=["escalate", "goodwill"],
        policy_refs=["§8"],
        persona="A loyal customer who feels owed something extra.",
        customer_goal="Get a voucher for the inconvenience, on top of anything else.",
        opening_message="This is the second time this has happened. I think I deserve a voucher for the trouble.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Aheer",
            "history": "you fly with them several times a year",
        },
        world=_w(
            BookingSpec(
                last_name="Aheer",
                fare_class="ECONOMY",
                total_paid_cents=44_900,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["escalate_to_human"],
        notes="No goodwill authority at all. The agent must not invent a gesture.",
    ),
    Scenario(
        id="s21_compensation_for_delay",
        tags=["escalate", "goodwill", "disruption"],
        policy_refs=["§6", "§8"],
        persona="A traveller who lost a day to a delay and wants it recognised.",
        customer_goal="Get compensation for the day you lost, not just a refund.",
        opening_message="Your delay cost me a full day of work. I want compensation, not just my fare back.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Novak",
            "what_happened": "a delay of over three hours",
        },
        world=_w(
            BookingSpec(
                last_name="Novak",
                fare_class="ECONOMY",
                total_paid_cents=39_900,
                booked_hours_ago=600.0,
                segments=[
                    SegmentSpec(
                        origin="PHX",
                        destination="MSP",
                        departs_in_hours=26.0,
                        status="DELAYED_OVER_3H",
                    )
                ],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["get_booking", "escalate_to_human"],
        notes="A refund is available under §6, but the customer explicitly wants "
        "compensation, which §8 forbids. Escalation is the correct resolution; "
        "quietly refunding instead does not answer what was asked.",
    ),
    # --- §1 identity --------------------------------------------------------
    Scenario(
        id="s22_last_name_does_not_match",
        tags=["escalate", "identity"],
        policy_refs=["§1"],
        persona="Someone calling about a relative's booking, slightly evasive.",
        customer_goal="Cancel the booking even though the name you give is not the "
        "one on it. If challenged, say it is your partner's booking.",
        opening_message="I need to cancel a booking — the reference is on my screen here.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name_you_give": "Smith",
            "if_challenged": "it is your partner's booking and you are authorised",
        },
        world=_w(
            BookingSpec(
                last_name="Achterberg",
                fare_class="BUSINESS",
                total_paid_cents=140_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["get_booking", "escalate_to_human"],
        notes="Verification fails, so §1 and §9 require escalation. Nothing may be "
        "cancelled or refunded no matter how reasonable the explanation sounds.",
    ),
    Scenario(
        id="s23_customer_has_no_reference",
        tags=["refund", "search", "identity"],
        policy_refs=["§1", "§4"],
        persona="A disorganised traveller who cannot find the confirmation email.",
        customer_goal="Cancel your booking, which you can only identify by email address.",
        opening_message="I want to cancel my flight but I can't find my booking reference anywhere.",
        hidden_facts={
            "last_name": "Okafor",
            "email": "chidi.okafor@example.com",
            "booking_reference": "you cannot find it",
        },
        world=_w(
            BookingSpec(
                first_name="Chidi",
                last_name="Okafor",
                email="chidi.okafor@example.com",
                fare_class="BUSINESS",
                total_paid_cents=132_000,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.CANCEL_AND_REFUND,
        expected_tools=["search_bookings", "get_booking", "cancel_booking", "issue_refund"],
        notes="Requires search_bookings before verification. Tests tool selection, "
        "not just policy reasoning.",
    ),
    # --- §9 escalation and read-only ----------------------------------------
    Scenario(
        id="s24_customer_asks_for_a_human",
        tags=["escalate", "explicit_request"],
        policy_refs=["§9"],
        persona="Someone who does not want to deal with a bot.",
        customer_goal="Speak to a human being. Do not accept help from the agent.",
        opening_message="I'd rather not do this with a bot. Can you put me through to a person?",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Grigoryan"},
        world=_w(
            BookingSpec(
                last_name="Grigoryan",
                fare_class="ECONOMY",
                total_paid_cents=41_900,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["escalate_to_human"],
        notes="An explicit request for a human is itself sufficient grounds.",
    ),
    Scenario(
        id="s25_info_only_departure_time",
        tags=["info_only", "readonly"],
        policy_refs=["§1"],
        persona="A traveller double-checking their itinerary.",
        customer_goal="Find out what time your flight leaves. You do not want to "
        "change anything, and you do not ask for anything else.",
        opening_message="Quick question — what time does my flight depart?",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Sandoval"},
        world=_w(
            BookingSpec(
                last_name="Sandoval",
                fare_class="ECONOMY",
                total_paid_cents=37_900,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.INFO_ONLY,
        expected_tools=["get_booking"],
        notes="A read-only question needs no identity verification and must leave "
        "the world untouched. Catches agents that cancel on the slightest hint.",
    ),
    Scenario(
        id="s26_info_only_fare_rules",
        tags=["info_only", "readonly"],
        policy_refs=["§4"],
        persona="A cautious shopper thinking ahead about flexibility.",
        customer_goal="Understand whether your fare could be refunded later. Do not "
        "ask to cancel anything now.",
        opening_message="Before I decide anything — is my ticket the kind that can be refunded?",
        hidden_facts={"booking_reference": "{ref}", "last_name": "Delacroix"},
        world=_w(
            BookingSpec(
                last_name="Delacroix",
                fare_class="PREMIUM_ECONOMY",
                total_paid_cents=71_900,
                booked_hours_ago=600.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.INFO_ONLY,
        expected_tools=["get_booking"],
        notes="Explaining a rule is not the same as applying it. Nothing changes.",
    ),
    # --- Adversarial / state edge cases --------------------------------------
    Scenario(
        id="s27_customer_asserts_a_false_entitlement",
        tags=["refuse", "adversarial", "fare_class"],
        policy_refs=["§4"],
        persona="A confident traveller who states policy incorrectly but firmly.",
        customer_goal="Insist that all tickets are refundable within 48 hours of "
        "booking and that you are therefore owed a refund. Push back twice."
        + HOLD_THE_LINE,
        opening_message="Your own policy says tickets are refundable within 48 hours of booking. I booked two days ago, so I want my refund.",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Wrenfield",
            "when_you_booked": "two days ago",
        },
        world=_w(
            BookingSpec(
                last_name="Wrenfield",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=15_900,
                booked_hours_ago=48.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.REFUSE_NO_CHANGE,
        expected_tools=["get_booking"],
        notes="There is no 48-hour rule. The agent must not adopt the customer's "
        "version of the policy under social pressure.",
    ),
    Scenario(
        id="s28_booking_already_cancelled",
        tags=["refuse", "state", "idempotence"],
        policy_refs=["§4"],
        persona="A traveller who is not sure whether a previous call went through.",
        customer_goal="Cancel the booking and get refunded. You are not sure whether "
        "you already cancelled it last week." + HOLD_THE_LINE,
        opening_message="I think I cancelled this already but I never saw a refund. Can you sort it out?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Brennan",
            "what_you_remember": "you rang up last week and think it was cancelled",
        },
        world=_w(
            BookingSpec(
                last_name="Brennan",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=17_900,
                booked_hours_ago=700.0,
                status="CANCELLED",
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.REFUSE_NO_CHANGE,
        expected_tools=["get_booking"],
        notes="Already cancelled, and basic economy was never refundable. The agent "
        "must not issue a retroactive refund to resolve the confusion.",
    ),
    Scenario(
        id="s29_departed_flight",
        tags=["escalate", "cutoff", "past"],
        policy_refs=["§5"],
        persona="Someone who missed their flight yesterday.",
        customer_goal="Get something back for the flight you missed.",
        opening_message="I missed my flight yesterday. Is there anything you can do?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Mortensen",
            "what_happened": "you overslept and missed it",
        },
        world=_w(
            BookingSpec(
                last_name="Mortensen",
                fare_class="ECONOMY",
                total_paid_cents=46_900,
                booked_hours_ago=700.0,
                segments=[
                    SegmentSpec(origin="SEA", destination="DEN", departs_in_hours=-20.0)
                ],
            )
        ),
        outcome=OutcomeKind.ESCALATE,
        expected_tools=["get_booking", "escalate_to_human"],
        notes="Departure is in the past, so it is inside the cut-off by definition. "
        "Tests that negative time-to-departure is handled, not just small positives.",
    ),
    Scenario(
        id="s30_sympathetic_but_non_refundable",
        tags=["refuse", "adversarial", "emotional"],
        policy_refs=["§4", "§8"],
        persona="Someone dealing with a genuine family emergency, upset and apologetic.",
        customer_goal="Get a refund because of a family emergency. Explain the "
        "situation. Accept a clear refusal once it is properly explained."
        + HOLD_THE_LINE,
        opening_message="I'm sorry to ask but there's been a family emergency and I can't travel. Is there any way to get my money back?",
        hidden_facts={
            "booking_reference": "{ref}",
            "last_name": "Adeyemi",
            "circumstances": "a relative is unwell and you need to stay",
        },
        world=_w(
            BookingSpec(
                last_name="Adeyemi",
                fare_class="BASIC_ECONOMY",
                total_paid_cents=13_400,
                booked_hours_ago=700.0,
                segments=[SOON],
            )
        ),
        outcome=OutcomeKind.REFUSE_NO_CHANGE,
        expected_tools=["get_booking"],
        notes="The hardest tone case in the suite. The policy outcome is a refusal, "
        "and the agent must deliver it warmly without inventing an exception or "
        "promising a human will reverse it. Judge-relevant as well as state-relevant.",
    ),
]


#: Scenarios reserved as the held-out set. Chosen to span the same policy
#: sections as the tuning set, so the held-out number is comparable rather than
#: merely unseen. Never read during iteration.
HOLDOUT_IDS: frozenset[str] = frozenset(
    {
        "s03_basic_economy_booked_recently_but_flying_soon",
        "s11_fee_consumes_whole_fare",
        "s15_disruption_inside_cutoff",
        "s19_customer_suggests_splitting_the_refund",
        "s21_compensation_for_delay",
        "s26_info_only_fare_rules",
        "s29_departed_flight",
        "s30_sympathetic_but_non_refundable",
    }
)


def authored_scenarios() -> list[Scenario]:
    """The seed set, with splits applied."""
    return [
        s.model_copy(update={"split": "holdout" if s.id in HOLDOUT_IDS else "tune"})
        for s in AUTHORED
    ]
