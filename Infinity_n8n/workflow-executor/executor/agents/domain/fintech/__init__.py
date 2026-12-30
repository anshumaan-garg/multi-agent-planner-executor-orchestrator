"""Fintech and banking: payments, digital banking, accounting, trading.

Every agent in this package is deterministic arithmetic, a published checksum, or
an explicitly-scoped model call. None of them invent a number. That is not
squeamishness -- in this domain a plausible fabricated figure is worse than an
error, because an error stops the workflow and a fabrication flows downstream
into something that looks like a reconciled ledger.
"""

from infinity_shared.manifest import DomainSpec

DOMAIN = DomainSpec(
    name="fintech",
    label="Fintech & Banking",
    description="Payments, digital banking, accounting and trading workflows.",
    prompt="""\
Money workflows have obligations that other workflows do not. When you plan one:

**Never move money twice.** Any step that initiates a payment, transfer or charge
must carry an idempotency key derived from something stable in the source data --
an invoice id, a transaction reference -- not a timestamp or a random value. A
retry that creates a second payment is the worst failure mode in this domain, and
retries are automatic here.

**Do not compute money with floating point.** Amounts are integer minor units
(pence, cents) or decimal strings. If a workflow needs arithmetic on amounts, use
an agent that does it, not a generic transform.

**Currency is part of an amount, never separate from it.** Two amounts cannot be
compared, summed or reconciled without agreeing on currency first.

**Validate before you transmit.** Account identifiers, card numbers and routing
codes have published checksums. Checking one costs nothing and catches a typo
before it becomes a failed or misdirected payment.

**Never put card numbers, full account numbers or credentials in a workflow's
data.** Validation agents here return a verdict and a masked form, never the
input echoed back. If a workflow needs to carry an instrument between steps, it
carries a token or a reference.

**Anything automated that affects a customer's money should be reviewable.** For
flows that release funds, close accounts, or act on fraud signals, prefer
producing a decision plus its reasoning for a person to approve over acting
directly -- and say so in the plan when you do.

Reconciliation, categorisation and anomaly detection are the common shapes here.
They are usually: pull two sources, normalise both, match, then report what did
not match -- and the unmatched remainder is the actual output, not an error.
""",
)
