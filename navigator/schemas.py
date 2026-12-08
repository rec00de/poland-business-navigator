"""Pydantic models shared by the pipeline: FactSheet now; Claim, Decision, Report later.

The FactSheet is the contract between intake, catalog rules, obligation cards
and eval cases. It holds categories only: it has no fields for names, ID
numbers or addresses, and rejects unknown keys, so personal data has nowhere
to go.
"""

from enum import StrEnum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")


class FactStatus(StrEnum):
    KNOWN = "known"
    UNKNOWN = "unknown"  # not asked yet, or the user does not know
    DECLINED = "declined"  # the user chose not to answer


class Fact(BaseModel, Generic[T]):
    """One fact: a value plus how we know it.

    YAML shorthand: a plain value means `known` (`employees_in_poland: 2`);
    use `{status: declined}` or `{status: unknown}` otherwise.
    """

    model_config = ConfigDict(extra="forbid")

    value: T | None = None
    status: FactStatus = FactStatus.UNKNOWN
    confirmed_by_user: bool = False

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return data
        return {"value": data, "status": FactStatus.KNOWN}

    @model_validator(mode="after")
    def _value_matches_status(self) -> "Fact[T]":
        if self.status is FactStatus.KNOWN and self.value is None:
            raise ValueError("a known fact needs a value")
        if self.status is not FactStatus.KNOWN and self.value is not None:
            raise ValueError(f"a fact with status {self.status} must not have a value")
        return self

    @property
    def known(self) -> bool:
        return self.status is FactStatus.KNOWN


# --- Closed option lists ---------------------------------------------------

ApplicantType = Literal["person", "company"]

ResidenceBasis = Literal[
    "not_resident",  # lives outside Poland
    "eu_registered_residence",  # EU/EEA/Swiss citizen with registered stay
    "temporary_residence_permit",
    "permanent_residence_permit",
    "eu_long_term_resident",
    "ukrainian_special_status",  # special act for Ukrainian citizens
    "visa",
    "other",
]

ItActivity = Literal["software_development", "it_consulting", "saas", "other_it"]

ClientType = Literal["b2b", "b2c", "both"]

ClientRegion = Literal["poland", "eu", "non_eu"]

PolishForm = Literal[
    "sole_proprietorship",  # jednoosobowa działalność gospodarcza (CEIDG)
    "sp_zoo",  # spółka z ograniczoną odpowiedzialnością
    "psa",  # prosta spółka akcyjna
    "branch",  # oddział przedsiębiorcy zagranicznego
    "none",  # no Polish entity
]


class FactSheet(BaseModel):
    """Facts about one IT-services situation. Every field defaults to `unknown`."""

    model_config = ConfigDict(extra="forbid")

    # Who is asking
    applicant_type: Fact[ApplicantType] = Field(
        default_factory=Fact, description="An individual, or an existing company acting through Poland"
    )
    citizenship_country: Fact[str] = Field(default_factory=Fact, description="Person: citizenship, ISO alpha-2")
    residence_basis: Fact[ResidenceBasis] = Field(
        default_factory=Fact, description="Person: legal basis of stay in Poland"
    )
    company_country: Fact[str] = Field(default_factory=Fact, description="Company: country of registration, ISO alpha-2")
    home_entity_form: Fact[str] = Field(
        default_factory=Fact, description="Company: legal form at home, e.g. GmbH, LLC (max 40 chars)"
    )

    # The business
    activity: Fact[ItActivity] = Field(default_factory=Fact)
    client_type: Fact[ClientType] = Field(default_factory=Fact)
    clients_in: Fact[list[ClientRegion]] = Field(default_factory=Fact, description="Where the clients are")
    city: Fact[str] = Field(default_factory=Fact, description="Polish city of activity, no street address")

    # Presence in Poland
    polish_entity: Fact[PolishForm] = Field(default_factory=Fact, description="Polish entity that exists today")
    forms_considered: Fact[list[PolishForm]] = Field(
        default_factory=Fact, description="Polish forms the user is choosing between"
    )
    office_in_poland: Fact[bool] = Field(default_factory=Fact)
    employees_in_poland: Fact[int] = Field(default_factory=Fact, description="Planned employees working in Poland")
    employees_non_eu: Fact[int] = Field(
        default_factory=Fact, description="Of those, citizens of non-EU/EEA countries"
    )
    founders: Fact[int] = Field(default_factory=Fact)
    manages_polish_company: Fact[bool] = Field(
        default_factory=Fact, description="Person: will be managing director of a Polish company"
    )
    plans_equity_incentives: Fact[bool] = Field(default_factory=Fact)

    # Money
    expected_annual_revenue_pln: Fact[int] = Field(default_factory=Fact)

    @model_validator(mode="after")
    def _check_values(self) -> "FactSheet":
        for key in ("citizenship_country", "company_country"):
            fact: Fact[str] = getattr(self, key)
            if fact.known and not (len(fact.value) == 2 and fact.value.isalpha() and fact.value.isupper()):
                raise ValueError(f"{key} must be an ISO alpha-2 code like DE, got {fact.value!r}")
        for key in ("employees_in_poland", "employees_non_eu", "founders", "expected_annual_revenue_pln"):
            fact_int: Fact[int] = getattr(self, key)
            if fact_int.known and fact_int.value < 0:
                raise ValueError(f"{key} must not be negative")
        if self.home_entity_form.known and len(self.home_entity_form.value) > 40:
            raise ValueError("home_entity_form is too long")
        return self

    def get(self, key: str) -> Fact[Any]:
        """Look up a fact by name, as obligation cards refer to it."""
        if key not in type(self).model_fields:
            raise KeyError(f"unknown fact {key!r}")
        return getattr(self, key)

    def unknown_keys(self) -> list[str]:
        """Facts not known yet: candidates for follow-up questions."""
        return [k for k in type(self).model_fields if getattr(self, k).status is FactStatus.UNKNOWN]
