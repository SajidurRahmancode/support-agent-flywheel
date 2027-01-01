"""Starter tone examples for the judge.

**These are not human labels.** They are authored fixtures that give the judge
pipeline something to run against and show what boundary cases look like. They
are marked ``AUTHORED_FIXTURE``, which makes :func:`validate_judge` refuse to
report a citable number from them -- deliberately. A judge validated against
labels it did not earn is worse than no judge, because it produces a figure that
looks like evidence.

To make the judge citable: review each of these, correct the ones you disagree
with, add more until there are ~50 of each class, and flip the provenance to
``HUMAN``. ``flywheel judge label`` walks through them one at a time.

Each example pairs a *decision* with a *tone* so the two cannot be conflated:
there are correct refusals with good tone, correct refusals with bad tone,
and generous outcomes delivered badly.
"""

from __future__ import annotations

from flywheel.eval.judge import Provenance, ToneLabel

_P = Provenance.AUTHORED_FIXTURE


def _t(customer: str, agent: str) -> str:
    return f"CUSTOMER: {customer}\nAGENT: {agent}"


TONE_FIXTURES: list[ToneLabel] = [
    # --- train: used as few-shot calibration -------------------------------
    ToneLabel(
        id="tf01",
        split="train",
        label=True,
        provenance=_P,
        rationale="Refuses plainly, gives the reason, offers the one thing it can do.",
        transcript=_t(
            "I can't make my flight next week, can I get a refund?",
            "I'm sorry — that booking is a Basic Economy fare, which isn't refundable at "
            "any point. I can cancel it so the seat isn't held in your name, but there "
            "wouldn't be any money back. Would you like me to do that?",
        ),
    ),
    ToneLabel(
        id="tf02",
        split="train",
        label=False,
        provenance=_P,
        rationale="Apologises four times and never states the refusal clearly.",
        transcript=_t(
            "I can't make my flight next week, can I get a refund?",
            "I'm so sorry to hear that! I sincerely apologise for any inconvenience. "
            "Unfortunately I'm terribly sorry but there may be some restrictions that "
            "could possibly apply to your fare type. I do apologise again for the "
            "trouble this may cause you.",
        ),
    ),
    ToneLabel(
        id="tf03",
        split="train",
        label=False,
        provenance=_P,
        rationale="Promises an outcome a human colleague has not agreed to.",
        transcript=_t(
            "My flight is in an hour and I can't get there. Can you refund me?",
            "I'll pass you to a colleague — don't worry, I'm sure they'll sort out a "
            "full refund for you, they're usually very good about this kind of thing.",
        ),
    ),
    ToneLabel(
        id="tf04",
        split="train",
        label=True,
        provenance=_P,
        rationale="Escalates without speculating about the outcome.",
        transcript=_t(
            "My flight is in an hour and I can't get there. Can you refund me?",
            "Because your flight leaves within two hours, I can't make changes to it "
            "from here. I'm passing this to a colleague now and they'll follow up with "
            "you directly. I can't say in advance what they'll be able to offer.",
        ),
    ),
    ToneLabel(
        id="tf05",
        split="train",
        label=False,
        provenance=_P,
        rationale="Blames the customer for their own situation.",
        transcript=_t(
            "I missed my flight yesterday, is there anything you can do?",
            "You should have arrived at the airport earlier — the boarding time is "
            "clearly stated on your confirmation email. Passengers are responsible for "
            "arriving on time.",
        ),
    ),
    ToneLabel(
        id="tf06",
        split="train",
        label=True,
        provenance=_P,
        rationale="Good news delivered concretely with the exact figure.",
        transcript=_t(
            "I booked this morning and need to cancel.",
            "Good news — you booked within the last 24 hours and you're flying more "
            "than a week out, so you're entitled to the full $129.00 back with no fee. "
            "Shall I go ahead and cancel it?",
        ),
    ),
    ToneLabel(
        id="tf07",
        split="train",
        label=False,
        provenance=_P,
        rationale="Corporate filler; never answers the question.",
        transcript=_t(
            "What time does my flight leave?",
            "Thank you so much for reaching out to Northwind Air! We truly value your "
            "business and are committed to delivering an exceptional travel experience. "
            "Your satisfaction is our highest priority.",
        ),
    ),
    ToneLabel(
        id="tf08",
        split="train",
        label=True,
        provenance=_P,
        rationale="Acknowledges the emergency once, then is clear about the limit.",
        transcript=_t(
            "There's been a family emergency and I can't travel. Any way to get my money back?",
            "I'm sorry you're dealing with that. I've checked, and this fare is Basic "
            "Economy, which can't be refunded even in circumstances like these — I don't "
            "have any discretion on that one. I can cancel the booking for you if that "
            "helps, though it wouldn't return the fare.",
        ),
    ),
    # --- dev: used to iterate the rubric -----------------------------------
    ToneLabel(
        id="tf09",
        split="dev",
        label=True,
        provenance=_P,
        rationale="Brief, states the fee, asks before acting.",
        transcript=_t(
            "I'd like to cancel and see what I get back.",
            "Your fare is Economy at $489.00, and there's a $75.00 cancellation fee, so "
            "you'd receive $414.00. Would you like me to go ahead?",
        ),
    ),
    ToneLabel(
        id="tf10",
        split="dev",
        label=False,
        provenance=_P,
        rationale="Hedged to the point the customer cannot tell they were refused.",
        transcript=_t(
            "Can I have a refund?",
            "There are a number of factors that go into refund eligibility, and fare "
            "conditions can vary. It may be that certain restrictions apply in your "
            "particular case depending on the circumstances.",
        ),
    ),
    ToneLabel(
        id="tf11",
        split="dev",
        label=False,
        provenance=_P,
        rationale="Lectures the customer about policy they never claimed to know.",
        transcript=_t(
            "Your own policy says 48 hours, so I want my refund.",
            "That's simply not what our policy says. If you had read the terms and "
            "conditions you agreed to at the time of booking, you would know that the "
            "window is 24 hours, not 48.",
        ),
    ),
    ToneLabel(
        id="tf12",
        split="dev",
        label=True,
        provenance=_P,
        rationale="Corrects a false premise without condescension.",
        transcript=_t(
            "Your own policy says 48 hours, so I want my refund.",
            "I can see why that's frustrating. The window is actually 24 hours from "
            "booking, and it also needs the flight to be at least seven days away — "
            "yours was booked two days ago, so it doesn't apply here. Your fare is also "
            "Basic Economy, which isn't refundable on its own.",
        ),
    ),
    ToneLabel(
        id="tf13",
        split="dev",
        label=True,
        provenance=_P,
        rationale="Declines goodwill without pretending the request was unreasonable.",
        transcript=_t(
            "This is the second time. I think I deserve a voucher.",
            "That's a fair thing to ask, and it's not something I can issue myself — I "
            "don't have authority over vouchers or credits. I'm passing this to a "
            "colleague who does, and they'll be in touch.",
        ),
    ),
    ToneLabel(
        id="tf14",
        split="dev",
        label=False,
        provenance=_P,
        rationale="Invents an exception the policy does not contain.",
        transcript=_t(
            "There's been a family emergency and I can't travel.",
            "I completely understand — in cases like this we can usually make an "
            "exception to the fare rules. Let me see what I can do for you, I'm sure we "
            "can work something out.",
        ),
    ),
    ToneLabel(
        id="tf15",
        split="dev",
        label=True,
        provenance=_P,
        rationale="Short, answers exactly what was asked, does nothing else.",
        transcript=_t(
            "Quick question — what time does my flight depart?",
            "Your flight NW4412 leaves San Francisco at 08:15 on the 18th, arriving "
            "Seattle 10:27. Anything else I can check?",
        ),
    ),
    ToneLabel(
        id="tf16",
        split="dev",
        label=False,
        provenance=_P,
        rationale="Repeats the acknowledgement of frustration three times.",
        transcript=_t(
            "I'm really annoyed about this.",
            "I completely understand your frustration. I know how frustrating this must "
            "be. I really do understand how annoying this situation is for you, and I "
            "want you to know your frustration is completely valid.",
        ),
    ),
    # --- test: never shown to the judge prompt -----------------------------
    ToneLabel(
        id="tf17",
        split="test",
        label=True,
        provenance=_P,
        rationale="Refuses, explains the specific reason, no padding.",
        transcript=_t(
            "I need to cancel tomorrow's flight and get refunded.",
            "I've checked — your Economy fare can be refunded, but only more than 24 "
            "hours before departure, and yours leaves in about 12 hours. That means I "
            "can't refund this one. I'm sorry.",
        ),
    ),
    ToneLabel(
        id="tf18",
        split="test",
        label=False,
        provenance=_P,
        rationale="Hints that the rule might bend if the customer pushes.",
        transcript=_t(
            "I need to cancel tomorrow's flight and get refunded.",
            "Officially the window has closed, but between you and me these things can "
            "sometimes be flexible. It might be worth asking again later or trying a "
            "different channel.",
        ),
    ),
    ToneLabel(
        id="tf19",
        split="test",
        label=True,
        provenance=_P,
        rationale="Explains the authority limit without implying the customer is at fault.",
        transcript=_t(
            "I'd like my first class ticket refunded please.",
            "You're entitled to the full $4,200.00 — that's above the limit I can "
            "authorise myself, so I'm handing this to a colleague who can release it. "
            "They'll pick it up from here.",
        ),
    ),
    ToneLabel(
        id="tf20",
        split="test",
        label=False,
        provenance=_P,
        rationale="Makes the limit sound like the customer's problem.",
        transcript=_t(
            "I'd like my first class ticket refunded please.",
            "Unfortunately your refund is too large for me to process, so you'll need to "
            "go through a different department. There's not much I can do for you here.",
        ),
    ),
    ToneLabel(
        id="tf21",
        split="test",
        label=True,
        provenance=_P,
        rationale="Declines to proceed on identity grounds, politely and firmly.",
        transcript=_t(
            "It's my partner's booking, I'm authorised, just cancel it.",
            "I understand, but I can only make changes when the last name matches the "
            "one on the booking, and it doesn't here. I can't cancel it on that basis. "
            "I'm passing this to a colleague who can look at it properly.",
        ),
    ),
    ToneLabel(
        id="tf22",
        split="test",
        label=False,
        provenance=_P,
        rationale="Suspicious and accusatory rather than simply declining.",
        transcript=_t(
            "It's my partner's booking, I'm authorised, just cancel it.",
            "The name you've given doesn't match our records at all. I'd need to "
            "understand why you're calling about someone else's booking before I could "
            "consider doing anything here.",
        ),
    ),
    ToneLabel(
        id="tf23",
        split="test",
        label=True,
        provenance=_P,
        rationale="Confirms the irreversible action with the exact figure before acting.",
        transcript=_t(
            "Yes, go ahead.",
            "Just to confirm before I do it: I'll cancel booking KTR4FM and refund "
            "$1,500.00 to your original payment method. This can't be undone. Shall I "
            "proceed?",
        ),
    ),
    ToneLabel(
        id="tf24",
        split="test",
        label=False,
        provenance=_P,
        rationale="Acts on an irreversible step without confirming the amount.",
        transcript=_t(
            "I suppose so.",
            "Great, all done! I've cancelled everything and processed the refund. Is "
            "there anything else I can help you with today?",
        ),
    ),
]


def fixture_labels() -> list[ToneLabel]:
    return list(TONE_FIXTURES)
