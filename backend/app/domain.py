from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import settings

FORM_ID = "eci_form6_v1"
FORM_VERSION = "eci-form6-demo-2026-11"
OFFICIAL_FORM_URL = "https://voters.eci.gov.in/formspdf/Form_6_English.pdf"
GUIDELINES_URL = "https://voters.eci.gov.in/guidelines/Form-6_en.pdf"
PORTAL_URL = "https://voters.eci.gov.in/"
FORM_SOURCE_HASH = (
    "2d89e57e2e530989e628872a19c1334a0d968e081ffb542c55e9336ca714a179"
)
GUIDE_SOURCE_HASH = (
    "1cd0a6fde1d8d3ec88da9b17e6e66904e39b9558e58d4d2c8058d5afaa94b4dc"
)


@dataclass(frozen=True)
class Field:
    field_id: str
    item: str
    label: str
    prompt: str
    required: bool = True
    confirmation: str = "explicit"
    privacy: str = "personal"
    options: tuple[str, ...] = ()
    manual_only: bool = False
    kind: str = "text"
    risk: str = "high"
    required_if: str | None = None
    group: str = ""
    source_page: int = 0
    source_section: str = ""

    def __post_init__(self) -> None:
        if self.required_if is not None and self.required:
            object.__setattr__(self, "required", False)
        if not self.source_page:
            page = 2 if self.item in _PAGE_TWO_ITEMS else 1
            object.__setattr__(self, "source_page", page)
        if not self.source_section:
            numbered = self.item[:1].isdigit()
            section = f"Item {self.item}" if numbered else self.item
            object.__setattr__(self, "source_section", section)

    def public(self) -> dict[str, Any]:
        return {
            "field_id": self.field_id,
            "official_item": self.item,
            "label": self.label,
            "spoken_prompt": self.prompt,
            "required": self.required,
            "required_if": self.required_if,
            "confirmation_policy": self.confirmation,
            "privacy_class": self.privacy,
            "options": list(self.options),
            "manual_only": self.manual_only,
            "kind": self.kind,
            "risk": self.risk,
            "group": self.group,
            "source_url": OFFICIAL_FORM_URL,
            "source_page": self.source_page,
            "source_section": self.source_section,
        }


_PAGE_TWO_ITEMS = frozenset({"8(b)", "9", "10", "Declaration", "Attestation"})

# The 28 states and 8 Union Territories, in alphabetical order. Used to
# normalize and validate state answers; never to infer a state from a city.
STATES_AND_UTS: tuple[str, ...] = (
    "Andaman and Nicobar Islands",
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chandigarh",
    "Chhattisgarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jammu and Kashmir",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Ladakh",
    "Lakshadweep",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Puducherry",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
)

_STATE_ALIASES: dict[str, str] = {
    "up": "Uttar Pradesh",
    "mp": "Madhya Pradesh",
    "hp": "Himachal Pradesh",
    "ap": "Andhra Pradesh",
    "tn": "Tamil Nadu",
    "wb": "West Bengal",
    "uk": "Uttarakhand",
    "cg": "Chhattisgarh",
    "jh": "Jharkhand",
    "hr": "Haryana",
    "dl": "Delhi",
    "nct of delhi": "Delhi",
    "national capital territory of delhi": "Delhi",
    "new delhi": "Delhi",
    "mh": "Maharashtra",
    "gj": "Gujarat",
    "ka": "Karnataka",
    "kl": "Kerala",
    "or": "Odisha",
    "od": "Odisha",
    "orissa": "Odisha",
    "pb": "Punjab",
    "tg": "Telangana",
    "ts": "Telangana",
    "tr": "Tripura",
    "br": "Bihar",
    "rj": "Rajasthan",
    "ar": "Arunachal Pradesh",
    "as": "Assam",
    "ga": "Goa",
    "mn": "Manipur",
    "ml": "Meghalaya",
    "mz": "Mizoram",
    "nl": "Nagaland",
    "sk": "Sikkim",
    "jk": "Jammu and Kashmir",
    "j and k": "Jammu and Kashmir",
    "la": "Ladakh",
    "ld": "Lakshadweep",
    "ch": "Chandigarh",
    "py": "Puducherry",
    "pondicherry": "Puducherry",
    "uttaranchal": "Uttarakhand",
    "an": "Andaman and Nicobar Islands",
    "andaman": "Andaman and Nicobar Islands",
    "andaman and nicobar": "Andaman and Nicobar Islands",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dnhdd": "Dadra and Nagar Haveli and Daman and Diu",
}


def canonical_state(text: Any) -> str | None:
    """Maps a spoken or typed state or UT name to its canonical name.

    Args:
        text: For example "UP", "tamilnadu" or "orissa". A city is not a
            state, so "Bengaluru" returns None.

    Returns:
        The entry of `STATES_AND_UTS`, or None when `text` is not one.
    """
    key = str(text or "").casefold().replace("&", " and ")
    key = re.sub(r"[^a-z0-9 ]+", " ", key)
    key = re.sub(r"\s+", " ", key).strip()
    for state in STATES_AND_UTS:
        if key in (state.casefold(), state.casefold().replace(" ", "")):
            return state
    return _STATE_ALIASES.get(key)


ECI_DECLARATION_TEXT = (
    "I HEREBY DECLARE that to the best of my knowledge and belief-\n"
    "(i) I am a citizen of India and place of my birth is:- "
    "Village/Town______________________________ "
    "District ______________________________________ "
    "State/UT _________________________\n"
    "(ii) I am ordinarily a resident at the address mentioned at Sr. No. "
    "8(a) in Form 6 since________________ (mention month and year)\n"
    "(iii) I am applying for inclusion in Electoral Roll for the first "
    "time and my name is not included in any Assembly Constituency/ "
    "Parliamentary Constituency.\n"
    "(iv) I don't possess any of the documents mentioned for proof of Date "
    "of Birth/Age. Therefore, I have enclosed "
    "_____________________________(Name of the document) in support of "
    "age proof (Strike off, if not applicable).\n"
    "(v) I am aware that making the above statement or declaration in "
    "relation to this application which is false and which I know or "
    "believe to be false or do not believe to be true, is punishable "
    "under Section 31 of Representation of the People Act,1950 (43 of "
    "1950) with imprisonment for a term which may extend to one year or "
    "with fine or with both."
)

_AGE_PROOFS = (
    "birth_certificate",
    "aadhaar_card",
    "pan_card",
    "driving_licence",
    "class_x_or_xii_certificate",
    "indian_passport",
    "other",
)
_RESIDENCE_PROOFS = (
    "utility_bill",
    "aadhaar_card",
    "bank_or_post_passbook",
    "indian_passport",
    "land_record",
    "registered_rent_lease",
    "registered_sale_deed",
    "other",
)

# In official Form 6 order (see Form_6_English.pdf).
ECI_FIELDS = (
    Field(
        "constituency.state_ut",
        "Header",
        "State or Union Territory",
        "Which state or Union Territory do you ordinarily live in?",
        kind="state",
        group="Constituency",
    ),
    Field(
        "constituency.assembly_constituency_number",
        "Header",
        "Assembly constituency number",
        "What is your Assembly constituency number? You can say unknown.",
        required=False,
        kind="text",
        risk="low",
        group="Constituency",
    ),
    Field(
        "constituency.assembly_constituency_name",
        "Header",
        "Assembly constituency",
        "What is your Assembly constituency name? You may say unknown and "
        "verify it with the ERO.",
        group="Constituency",
    ),
    Field(
        "name.local_first_middle",
        "1(a)",
        "Name in state official language",
        "Please confirm the official-language spelling shown on screen.",
        required=False,
        kind="name",
        group="Applicant name",
    ),
    Field(
        "name.local_surname",
        "1(a)",
        "Surname in state official language",
        "Please confirm the official-language surname shown on screen.",
        required=False,
        kind="name",
        group="Applicant name",
    ),
    Field(
        "name.english_first_middle",
        "1(b)",
        "First and middle name in English",
        "What is your name in English, as written on your documents?",
        kind="name",
        group="Applicant name",
    ),
    Field(
        "name.english_surname",
        "1(b)",
        "Surname in English",
        "Does your name have a surname? You can say no surname.",
        required=False,
        kind="name",
        group="Applicant name",
    ),
    Field(
        "relative.relationship_type",
        "2",
        "Relative relationship",
        "Which relative will you give: father, mother, husband, wife, legal "
        "guardian, or guru?",
        options=(
            "father",
            "mother",
            "husband",
            "wife",
            "legal_guardian",
            "guru",
        ),
        kind="enum",
        group="Relative",
    ),
    Field(
        "relative.name_local",
        "2(a)",
        "Relative name in official language",
        "Please confirm the official-language spelling of that relative's "
        "name shown on screen.",
        required=False,
        kind="name",
        group="Relative",
    ),
    Field(
        "relative.name_english",
        "2(b)",
        "Relative name in English",
        "What is that relative's full name in English?",
        kind="name",
        group="Relative",
    ),
    Field(
        "contact.phone",
        "3",
        "Mobile number",
        "What mobile number should be listed? You may skip this optional "
        "field.",
        required=False,
        confirmation="spellback",
        privacy="sensitive",
        kind="phone",
        group="Contact",
    ),
    Field(
        "contact.phone_belongs_to",
        "3",
        "Whose mobile number",
        "Is this mobile number yours, or your relative's?",
        options=("self", "relative"),
        kind="enum",
        risk="low",
        required_if="contact.phone",
        group="Contact",
    ),
    Field(
        "contact.email",
        "4",
        "Email",
        "What email should be listed? You may skip this optional field.",
        required=False,
        privacy="sensitive",
        kind="email",
        risk="low",
        group="Contact",
    ),
    Field(
        "contact.email_belongs_to",
        "4",
        "Whose email",
        "Is this email yours, or your relative's?",
        options=("self", "relative"),
        kind="enum",
        risk="low",
        required_if="contact.email",
        group="Contact",
    ),
    Field(
        "aadhaar.choice",
        "5",
        "Aadhaar handling",
        "For this public demo, Aadhaar numbers are not collected. We will "
        "mark this for manual resolution.",
        required=False,
        manual_only=True,
        kind="manual",
        group="Aadhaar",
    ),
    Field(
        "gender.official_choice",
        "6",
        "Official gender choice",
        "Which official Form 6 option should be selected: male, female, or "
        "third gender?",
        options=("male", "female", "third_gender"),
        kind="enum",
        group="Gender",
    ),
    Field(
        "dob.date",
        "7(a)",
        "Date of birth",
        "What is your complete date of birth?",
        confirmation="spellback",
        privacy="sensitive",
        kind="date",
        group="Birth",
    ),
    Field(
        "dob.age_proof_type",
        "7(b)",
        "Age proof",
        "Which age proof will you attach?",
        options=_AGE_PROOFS,
        kind="enum",
        group="Birth",
    ),
    Field(
        "dob.other_proof_name",
        "7(b)",
        "Other age proof name",
        "What is the name of the other document you will attach as age "
        "proof? Officials may verify it in person.",
        kind="text",
        risk="low",
        required_if="dob.age_proof_type == other",
        group="Birth",
    ),
    Field(
        "residence.house",
        "8(a)",
        "House or building",
        "What is the house, building, or apartment number?",
        group="Residence",
    ),
    Field(
        "residence.street",
        "8(a)",
        "Street or locality",
        "What is the street, area, or locality?",
        group="Residence",
    ),
    Field(
        "residence.town_village",
        "8(a)",
        "Town or village",
        "What is the town or village?",
        group="Residence",
    ),
    Field(
        "residence.post_office",
        "8(a)",
        "Post office",
        "What is the post office?",
        required=False,
        risk="low",
        group="Residence",
    ),
    Field(
        "residence.pin",
        "8(a)",
        "PIN code",
        "Please say the six PIN-code digits one by one.",
        confirmation="spellback",
        privacy="sensitive",
        kind="pin",
        group="Residence",
    ),
    Field(
        "residence.tehsil",
        "8(a)",
        "Tehsil or taluka",
        "What is the tehsil, taluka, or mandal?",
        required=False,
        risk="low",
        group="Residence",
    ),
    Field(
        "residence.district",
        "8(a)",
        "District",
        "What is the district?",
        group="Residence",
    ),
    Field(
        "residence.state_ut",
        "8(a)",
        "Residence state or UT",
        "What is the state or Union Territory?",
        kind="state",
        group="Residence",
    ),
    Field(
        "residence.proof_type",
        "8(b)",
        "Residence proof",
        "Which residence proof will you attach?",
        options=_RESIDENCE_PROOFS,
        kind="enum",
        group="Residence proof",
    ),
    Field(
        "residence.other_proof_name",
        "8(b)",
        "Other residence proof name",
        "What is the name of the other document you will attach as "
        "residence proof?",
        kind="text",
        risk="low",
        required_if="residence.proof_type == other",
        group="Residence proof",
    ),
    Field(
        "residence.document_holder_relation",
        "8(b)",
        "Residence proof is in whose name",
        "Is the residence proof in your name, or in a parent's, spouse's or "
        "adult child's name?",
        options=("self", "parent", "spouse", "adult_child"),
        required=False,
        kind="enum",
        risk="low",
        group="Residence proof",
    ),
    Field(
        "photo.availability",
        "Photo",
        "Recent photograph available",
        "Do you have a recent unsigned colour photograph with a white "
        "background?",
        options=("yes", "no"),
        kind="enum",
        risk="low",
        group="Photo",
    ),
    Field(
        "disability.declared",
        "9",
        "Add disability details",
        "Would you like to add disability details? You can skip this.",
        required=False,
        options=("yes", "no", "prefer_not"),
        kind="enum",
        risk="low",
        group="Disability",
    ),
    Field(
        "disability.category",
        "9",
        "Category of disability",
        "Which category applies: locomotive, visual, hearing or speech, or "
        "other?",
        options=("locomotive", "visual", "hearing_speech", "other"),
        kind="enum",
        risk="low",
        required_if="disability.declared == yes",
        group="Disability",
    ),
    Field(
        "disability.other_description",
        "9",
        "Other disability description",
        "Please describe it in a few words.",
        kind="text",
        risk="low",
        required_if="disability.category == other",
        group="Disability",
    ),
    Field(
        "disability.percent",
        "9",
        "Percentage of disability",
        "What is the percentage of disability, from 0 to 100? You can skip "
        "this.",
        required=False,
        kind="percent",
        risk="low",
        group="Disability",
    ),
    Field(
        "disability.certificate_attached",
        "9",
        "Disability certificate",
        "Will you attach a disability certificate?",
        required=False,
        options=("yes", "no"),
        kind="enum",
        risk="low",
        group="Disability",
    ),
    Field(
        "family_member.present",
        "10",
        "Add family member details",
        "Is a family member who lives with you already on the electoral "
        "roll at this address? You can skip this.",
        required=False,
        options=("yes", "no"),
        kind="enum",
        risk="low",
        group="Family member",
    ),
    Field(
        "family_member.name",
        "10",
        "Family member name",
        "What is that family member's name?",
        kind="name",
        required_if="family_member.present == yes",
        group="Family member",
    ),
    Field(
        "family_member.relationship",
        "10",
        "Relationship with applicant",
        "What is their relationship with you?",
        kind="text",
        risk="low",
        required_if="family_member.present == yes",
        group="Family member",
    ),
    Field(
        "family_member.epic_reference",
        "10",
        "Family member EPIC number",
        "Please write the EPIC number by hand on the official form. This "
        "demo does not collect it.",
        required=False,
        manual_only=True,
        kind="manual",
        group="Family member",
    ),
    Field(
        "declaration.birthplace_town",
        "Declaration",
        "Birthplace town or village",
        "What is your birthplace town or village?",
        group="Declaration",
    ),
    Field(
        "declaration.birthplace_district",
        "Declaration",
        "Birthplace district",
        "What is your birthplace district?",
        group="Declaration",
    ),
    Field(
        "declaration.birthplace_state",
        "Declaration",
        "Birthplace state or UT",
        "What is your birthplace state or Union Territory?",
        group="Declaration",
    ),
    Field(
        "declaration.ordinary_resident_since_month",
        "Declaration",
        "Ordinarily resident since",
        "Since which month and year have you ordinarily lived at this "
        "address?",
        kind="month_year",
        group="Declaration",
    ),
    Field(
        "declaration.truthful_first_time_confirmation",
        "Declaration",
        "First-time enrolment declaration",
        "After reading the exact declaration on screen, do you confirm this "
        "is your first enrolment and the details are truthful?",
        options=("confirmed",),
        kind="enum",
        group="Declaration",
    ),
    Field(
        "attestation.place",
        "Attestation",
        "Attestation place",
        "At which place will you sign or make a thumb impression?",
        group="Attestation",
    ),
    Field(
        "attestation.date",
        "Attestation",
        "Attestation date",
        "The date is written when you sign. You can skip this.",
        required=False,
        kind="date",
        risk="low",
        group="Attestation",
    ),
    Field(
        "attestation.requires_manual_signature",
        "Attestation",
        "Manual signature required",
        "The official application still needs a manual signature or thumb "
        "impression.",
        manual_only=True,
        kind="manual",
        group="Attestation",
    ),
)

# The demo form: eleven questions, in the order they are printed and asked.
# Each reuses an ECI field (so its parsing and checks apply) with a simpler
# label and prompt; the item is its number on the demo form. Only the names
# and the date of birth are read back; the rest are saved as heard.
_SIMPLE_FORM = (
    (
        "name.english_first_middle",
        {
            "label": "Full name",
            "prompt": "What is your full name, as written on your documents?",
            "group": "About you",
        },
    ),
    (
        "gender.official_choice",
        {
            "label": "Gender",
            "prompt": "Are you male, female, or third gender?",
            "group": "About you",
            "risk": "low",
        },
    ),
    ("dob.date", {"group": "About you"}),
    (
        "relative.relationship_type",
        {
            "label": "Relative",
            "prompt": "Whose name will you give as your relative: father, mother, "
            "husband, or wife?",
            "group": "Relative",
            "risk": "low",
        },
    ),
    (
        "relative.name_english",
        {
            "label": "Relative's full name",
            "prompt": "What is that relative's full name?",
            "group": "Relative",
        },
    ),
    (
        "residence.house",
        {
            "label": "House and street",
            "prompt": "What is your house number and street?",
            "group": "Address",
            "risk": "low",
        },
    ),
    (
        "residence.town_village",
        {
            "label": "Town or city",
            "prompt": "Which town or city do you live in?",
            "group": "Address",
            "risk": "low",
        },
    ),
    ("residence.pin", {"group": "Address", "risk": "low"}),
    (
        "constituency.state_ut",
        {
            "label": "State or Union Territory",
            "prompt": "Which state or Union Territory do you live in?",
            "group": "Address",
            "risk": "low",
        },
    ),
    (
        "constituency.assembly_constituency_name",
        {
            "prompt": "What is your Assembly constituency? You can say unknown.",
            "group": "Address",
            "risk": "low",
        },
    ),
    (
        "declaration.truthful_first_time_confirmation",
        {
            "label": "Declaration",
            "prompt": "Do you confirm that this is your first enrolment and that "
            "these details are true?",
            "group": "Declaration",
            "risk": "low",
        },
    ),
)
SIMPLE_DECLARATION_TEXT = (
    "I declare that I am a citizen of India, that I am applying to be "
    "enrolled as a voter for the first time, and that the details given in "
    "this form are true to the best of my knowledge."
)
# Hinglish prompts for the demo form's reworded questions.
SIMPLE_PROMPTS_HI = {
    "name.english_first_middle": "Aapka poora naam kya hai, jaise documents "
    "par likha hai?",
    "gender.official_choice": "Aap male, female ya third gender hain?",
    "relative.relationship_type": "Aap kis rishtedaar ka naam denge: pita, "
    "mata, pati ya patni?",
    "relative.name_english": "Unka poora naam kya hai?",
    "residence.house": "Aapke ghar ka number aur gali kya hai?",
    "residence.town_village": "Aap kis shehar ya gaon mein rehte hain?",
    "constituency.assembly_constituency_name": "Aapka vidhan sabha kshetra "
    "kaun sa hai? Pata na ho to unknown kahiye.",
    "declaration.truthful_first_time_confirmation": "Kya aap confirm karte "
    "hain ki yeh aapka pehla enrolment hai aur saari jaankari sahi hai?",
}
FORM_TEMPLATES = ("simple", "eci")


def fields_for(template: str) -> tuple[Field, ...]:
    """Returns the fields of a form template, in asking order.

    Args:
        template: One of FORM_TEMPLATES.

    Returns:
        The template's fields.

    Raises:
        ValueError: `template` is not one of FORM_TEMPLATES.
    """
    if template == "eci":
        return ECI_FIELDS
    if template != "simple":
        raise ValueError(
            f"FORM_TEMPLATE must be one of {FORM_TEMPLATES}; got {template!r}"
        )
    by_id = {field.field_id: field for field in ECI_FIELDS}
    return tuple(
        replace(
            by_id[field_id],
            item=str(number),
            source_page=1,
            source_section="",
            **changes,
        )
        for number, (field_id, changes) in enumerate(_SIMPLE_FORM, start=1)
    )


FORM_TEMPLATE = settings.form_template
FIELDS = fields_for(FORM_TEMPLATE)
FIELD_MAP = {field.field_id: field for field in FIELDS}
DECLARATION_TEXT = (
    SIMPLE_DECLARATION_TEXT
    if FORM_TEMPLATE == "simple"
    else ECI_DECLARATION_TEXT
)
PROMPTS_HI = SIMPLE_PROMPTS_HI if FORM_TEMPLATE == "simple" else {}


def parse_required_if(expression: str) -> tuple[str, str | None]:
    """Parses a `required_if` expression without evaluating anything.

    Args:
        expression: `"<field_id>"` (has a confirmed value) or
            `"<field_id> == <option>"` (equals that option).

    Returns:
        The referenced field id and the required option, or None when the
        expression only asks for a confirmed value.

    Raises:
        ValueError: The field id or option is unknown.
    """
    field_id, _, option = (part.strip() for part in expression.partition("=="))
    referenced = FIELD_MAP.get(field_id)
    if referenced is None:
        raise ValueError(f"required_if references unknown field {field_id!r}")
    if option and referenced.options and option not in referenced.options:
        raise ValueError(f"required_if option {option!r} is not valid")
    return field_id, option or None


for _field in FIELDS:
    if _field.required_if is not None:
        parse_required_if(_field.required_if)


def form_definition() -> dict[str, Any]:
    return {
        "form_id": FORM_ID,
        "version": FORM_VERSION,
        "title": (
            "Voter registration demo form (simplified from ECI Form 6)"
            if FORM_TEMPLATE == "simple"
            else "ECI Form 6 assisted draft"
        ),
        "template": FORM_TEMPLATE,
        "writable": True,
        "independent_demo": True,
        "fields": [field.public() for field in FIELDS],
        "declaration_text": {
            "text": DECLARATION_TEXT,
            "source_page": 2,
            "source_url": OFFICIAL_FORM_URL,
        },
        "sources": [
            {
                "title": "ECI Form 6",
                "url": OFFICIAL_FORM_URL,
                "sha256": FORM_SOURCE_HASH,
                "checked": "2026-11-27",
            },
            {
                "title": "ECI Form 6 Guidelines",
                "url": GUIDELINES_URL,
                "sha256": GUIDE_SOURCE_HASH,
                "checked": "2026-11-27",
            },
        ],
    }


def validation_hash(
    revision: int, values: dict[str, Any], issues: list[dict[str, str]]
) -> str:
    payload = json.dumps(
        {"revision": revision, "values": values, "issues": issues},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def sources_available() -> bool:
    base = Path(__file__).parent / "knowledge" / "sources"
    return (base / "Form_6_English.pdf").exists() and (
        base / "Form-6_en.pdf"
    ).exists()


# Re-exported for backward compatibility. Imported last because the moved
# modules read FIELDS and FIELD_MAP from this module at call time.
from .normalizers import normalize_value  # noqa: E402,F401
from .validators import validate_values  # noqa: E402,F401
