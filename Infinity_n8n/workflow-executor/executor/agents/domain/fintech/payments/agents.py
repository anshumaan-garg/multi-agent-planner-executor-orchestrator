"""Payment instrument validation and currency conversion."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, Field

from executor.context import RunContext
from executor.errors import AgentFailed
from executor.registry import Agent, agent

DOMAIN = "fintech"
SUBDOMAIN = "payments"


def _money(value: Any, field: str) -> Decimal:
    """Parse an amount without ever going through a float."""
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise AgentFailed(f"{field} is not a valid amount: {value!r}") from exc


def _round(value: Decimal, places: int = 2) -> Decimal:
    return value.quantize(Decimal(10) ** -places, rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------- #
# Instrument validation
# --------------------------------------------------------------------------- #


@agent(
    name="validate_iban",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['iban', 'sepa', 'bank account', 'sort code'],
    description=(
        "Check an IBAN's country, length and mod-97 checksum, and return it "
        "formatted and masked. Use it before submitting a transfer, so a mistyped "
        "account is caught locally instead of becoming a failed or misdirected "
        "payment."
    ),
    tags=["fintech", "payments", "validation"],
)
class ValidateIban(Agent):
    #: Published IBAN lengths. A country not listed still gets its checksum
    #: verified; only the length check is skipped.
    LENGTHS = {
        "AD": 24, "AE": 23, "AT": 20, "BE": 16, "BG": 22, "BH": 22, "BR": 29,
        "CH": 21, "CY": 28, "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24,
        "FI": 18, "FR": 27, "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22,
        "IL": 23, "IS": 26, "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
        "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24,
        "SA": 24, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "TR": 26,
    }

    class Input(BaseModel):
        iban: str = Field(min_length=1, description="With or without spaces")

    class Output(BaseModel):
        valid: bool
        country: str = ""
        masked: str = Field("", description="Only the last four characters are shown")
        formatted: str = Field("", description="Grouped in fours, when valid")
        reason: str = Field("", description="Why it failed, when it did")

    async def run(self, i: Input, cfg: Any, ctx: RunContext) -> Output:
        raw = re.sub(r"\s+", "", i.iban).upper()

        if not re.fullmatch(r"[A-Z0-9]+", raw or ""):
            return self.Output(valid=False, reason="contains characters an IBAN cannot have")
        if len(raw) < 5:
            return self.Output(valid=False, reason="too short to be an IBAN")

        country = raw[:2]
        if not country.isalpha():
            return self.Output(valid=False, reason="does not start with a country code")

        expected = self.LENGTHS.get(country)
        if expected and len(raw) != expected:
            return self.Output(
                valid=False,
                country=country,
                reason=f"{country} IBANs are {expected} characters; this is {len(raw)}",
            )

        # mod-97: move the first four characters to the end, letters become
        # numbers (A=10), and the whole thing must leave a remainder of 1.
        moved = raw[4:] + raw[:4]
        digits = "".join(str(int(c, 36)) for c in moved)
        if int(digits) % 97 != 1:
            return self.Output(
                valid=False, country=country, reason="checksum failed -- likely a typo"
            )

        masked = "*" * (len(raw) - 4) + raw[-4:]
        ctx.log(f"valid {country} IBAN ending {raw[-4:]}")
        return self.Output(
            valid=True,
            country=country,
            masked=masked,
            formatted=" ".join(raw[n : n + 4] for n in range(0, len(raw), 4)),
        )


@agent(
    name="validate_card",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['card', 'visa', 'mastercard', 'amex', 'rupay', 'pan'],
    description=(
        "Check a card number's Luhn checksum and identify its network, returning "
        "only a masked form. Use it to reject a mistyped card before it reaches a "
        "payment processor. It never returns the number it was given."
    ),
    tags=["fintech", "payments", "validation"],
)
class ValidateCard(Agent):
    NETWORKS = [
        ("visa", r"^4\d{12}(\d{3})?(\d{3})?$"),
        ("mastercard", r"^(5[1-5]\d{14}|2(2[2-9]\d{12}|[3-6]\d{13}|7[01]\d{12}|720\d{12}))$"),
        ("amex", r"^3[47]\d{13}$"),
        ("discover", r"^6(?:011|5\d{2}|4[4-9]\d)\d{12}$"),
        ("jcb", r"^(?:2131|1800|35\d{3})\d{11}$"),
        ("diners", r"^3(?:0[0-5]|[68]\d)\d{11}$"),
        ("unionpay", r"^62\d{14,17}$"),
        ("rupay", r"^(6521|6522|8172|8173|8174|8175)\d{12}$"),
    ]

    class Input(BaseModel):
        number: str = Field(min_length=1, description="Digits, spaces or dashes")
        expiry_month: int | None = Field(None, ge=1, le=12)
        expiry_year: int | None = Field(None, ge=2000, le=2100)

    class Output(BaseModel):
        valid: bool
        network: str = Field("", description="visa, mastercard, amex, ...")
        masked: str = Field("", description="Last four digits only")
        expired: bool | None = Field(None, description="Only set when an expiry was given")
        reason: str = ""

    async def run(self, i: Input, cfg: Any, ctx: RunContext) -> Output:
        digits = re.sub(r"[\s-]", "", i.number)
        masked = f"****{digits[-4:]}" if len(digits) >= 4 else "****"

        if not digits.isdigit():
            return self.Output(valid=False, reason="contains non-digits")
        if not 12 <= len(digits) <= 19:
            return self.Output(
                valid=False, masked=masked, reason=f"{len(digits)} digits is not a card length"
            )

        # Luhn: double every second digit from the right, subtract 9 from any
        # result above nine, and the total must divide by ten.
        total = 0
        for index, char in enumerate(reversed(digits)):
            value = int(char)
            if index % 2 == 1:
                value *= 2
                if value > 9:
                    value -= 9
            total += value

        if total % 10 != 0:
            return self.Output(valid=False, masked=masked, reason="checksum failed -- likely a typo")

        network = next((name for name, pattern in self.NETWORKS if re.match(pattern, digits)), "")

        expired: bool | None = None
        if i.expiry_month and i.expiry_year:
            today = date.today()
            expired = (i.expiry_year, i.expiry_month) < (today.year, today.month)

        ctx.log(f"valid {network or 'unrecognised'} card {masked}")
        return self.Output(
            valid=True,
            network=network,
            masked=masked,
            expired=expired,
            reason="the card is past its expiry date" if expired else "",
        )


@agent(
    name="fx_convert",
    domain=DOMAIN,
    subdomain=SUBDOMAIN,
    aliases=['fx', 'currency', 'exchange rate', 'forex'],
    description=(
        "Convert an amount between currencies using rates you supply, with correct "
        "decimal rounding per currency. Use it after fetching rates from a rate "
        "source -- it does no lookup of its own and will never guess a rate."
    ),
    tags=["fintech", "currency", "calculation"],
)
class FxConvert(Agent):
    #: Currencies whose minor unit is not two decimal places.
    PLACES = {"JPY": 0, "KRW": 0, "VND": 0, "CLP": 0, "ISK": 0, "BHD": 3, "KWD": 3, "OMR": 3}

    class Config(BaseModel):
        rounding_places: int | None = Field(
            None, description="Override the currency's usual minor unit"
        )

    class Input(BaseModel):
        amount: float | str
        from_currency: str = Field(min_length=3, max_length=3)
        to_currency: str = Field(min_length=3, max_length=3)
        rate: float | str = Field(description="How many units of to_currency per unit of from_currency")

    class Output(BaseModel):
        amount: str
        currency: str
        rate_used: str
        original: str
        original_currency: str

    async def run(self, i: Input, cfg: Config, ctx: RunContext) -> Output:
        source = i.from_currency.upper()
        target = i.to_currency.upper()

        amount = _money(i.amount, "amount")
        rate = _money(i.rate, "rate")
        if rate <= 0:
            raise AgentFailed(f"a rate must be positive, got {rate}")

        places = cfg.rounding_places if cfg.rounding_places is not None else self.PLACES.get(target, 2)
        converted = _round(amount * rate, places)

        ctx.log(f"{amount} {source} -> {converted} {target} at {rate}")
        return self.Output(
            amount=str(converted),
            currency=target,
            rate_used=str(rate),
            original=str(amount),
            original_currency=source,
        )
