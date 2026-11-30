"""User-facing reply strings, keyed for per-language lookup.

Field prompts stay in domain.py. Streams may add keys (append-only) and add
translations under new language codes.
"""

from __future__ import annotations

REPLIES: dict[str, dict[str, str]] = {
    "welcome": {
        "en": (
            "Namaste, I am FormMitra. I help you understand government forms "
            "and prepare your Form 6 draft. This is not an official "
            "government portal. Let's begin. Are you registering as a voter "
            "for the first time, or are you already enrolled and need a "
            "shift or correction?"
        ),
    },
    "session_not_found": {"en": "This draft session was not found."},
    "stale_revision": {"en": "The draft changed. Refresh and try again."},
    "stale_approval": {
        "en": "Approval is only valid for the reviewed revision."
    },
    "empty_message": {"en": "Please say or type a message."},
    "empty_supervisor_prompt": {"en": "The supervisor prompt cannot be empty."},
    "supervisor_prompt_too_long": {
        "en": "The supervisor prompt must be at most 6000 characters."
    },
    "agent_fixed_boundaries": {
        "en": (
            "One local retriever tool; source-only answers; no government "
            "submission, identity verification, signature, acknowledgement, "
            "or official decision."
        ),
    },
    "agent_fixed_boundaries_form_agent": {
        "en": (
            "Guarded tools only: form state, FAQ retrieval, triage, start, "
            "propose, confirm, reject, clarify, skip, missing list, review, "
            "export approval, and session control. The engine decides what "
            "is saved; source-only answers; no government submission, "
            "identity verification, signature, acknowledgement, or official "
            "decision."
        ),
    },
    "consent_required": {
        "en": "Explicit consent is required before a draft starts."
    },
    "unsupported_route_start": {
        "en": (
            "A previously enrolled voter should verify the Form 8 workflow; "
            "Form 6 was not started."
        ),
    },
    "unsupported_route": {
        "en": "A previously enrolled voter should verify the Form 8 workflow."
    },
    "rag_agent_failed": {
        "en": "The reviewed Form 6 guidance agent is temporarily unavailable."
    },
    "generation_cancelled": {"en": "A newer voice turn replaced this one."},
    "manual_field": {
        "en": "This field must be resolved manually outside the demo."
    },
    "triage_question": {
        "en": (
            "To guide you correctly, are you registering as a voter for the "
            "first time, or are you already enrolled and need a shift or "
            "correction?"
        ),
    },
    "start_consent_question": {
        "en": (
            "Form 6 appears suitable for a first-time enrolment. Should I "
            "start your Form 6 draft now?"
        ),
    },
    "start_consent_phrase": {"en": "Please say, yes, start my draft."},
    "routed_form8": {
        "en": (
            "Because you said you were already enrolled or need a shift or "
            "correction, Form 8 is likely relevant. I have not started a "
            "Form 6 draft. Please verify on the official ECI portal."
        ),
    },
    "draft_started": {"en": "Great, I have started your Form 6 draft. {next}"},
    "review_draft": {"en": "Let us review the draft."},
    "continue_with": {"en": "We can continue: {prompt}"},
    "saved": {"en": "Saved {labels}."},
    "all_fields_present": {
        "en": (
            "All required demo fields are present. Ask me to review the "
            "draft."
        ),
    },
    "could_not_map": {"en": "I could not safely map that answer. {prompt}"},
    "ask_for_review": {"en": "Please ask for a review."},
    "explicit_approval_required": {
        "en": "Say yes only after the current review to approve draft export."
    },
    "review_required": {
        "en": "Review the complete current revision before approving export."
    },
    "validation_blocked": {"en": "Required fields are still missing."},
    "approval_required": {
        "en": "The current revision has not been approved for export."
    },
    "draft_not_ready": {"en": "No approved current draft document exists."},
    "disclaimer": {
        "en": (
            "Independent demonstration. This draft has not been submitted "
            "to ECI."
        ),
    },
    "field_required": {"en": "{label} is required and cannot be skipped."},
    "paused_no_edit": {
        "en": "This draft is paused. Resume it before changing any answers."
    },
    "unknown_field": {"en": "Unknown field: {field_id}."},
    "invalid_mode": {"en": "Unknown mode {mode}."},
    "invalid_mode_transition": {"en": "Cannot move from {previous} to {mode}."},
    "confirm_readback": {"en": "I heard {heard}. Is that correct?"},
    "session_reset": {
        "en": "I have deleted this draft. You can start again any time."
    },
    # Stream 02: spellbacks, confirmation and clarification.
    "spellback.name": {
        "en": "{value}, spelled {letters}",
        "hinglish": "{value}, spelling {letters}",
    },
    "spellback.date": {
        "en": "{day} {month} {year}",
        "hinglish": "{day} {month}, {year_words}",
    },
    "spellback.month_year": {
        "en": "{month} {year}",
        "hinglish": "{month}, {year_words}",
    },
    "spellback.digits": {
        "en": "{groups}",
        "hinglish": "{groups}",
    },
    "spellback.enum": {"en": "{label}", "hinglish": "{label}"},
    "spellback.email": {"en": "{spoken}", "hinglish": "{spoken}"},
    "spellback.text": {"en": "{value}", "hinglish": "{value}"},
    "confirm.ask": {
        "en": "I heard {heard}. Is that correct? Say yes, or tell me the "
        "right value.",
        "hinglish": "Maine suna: {heard}. Kya yeh sahi hai? Haan bolein, "
        "ya sahi value bataiye.",
    },
    "confirm.unclear": {
        "en": "Sorry, I need a clear yes or no. {ask}",
        "hinglish": "Maaf kijiye, mujhe saaf haan ya nahi chahiye. {ask}",
    },
    "skipped": {
        "en": "Skipped {labels}.",
        "hinglish": "Chhod diya: {labels}.",
    },
    "confirm.saved_next": {
        "en": "Confirmed {labels}. {next}",
        "hinglish": "Confirm ho gaya: {labels}. {next}",
    },
    "confirm.rejected": {
        "en": "Okay, I discarded that. {prompt}",
        "hinglish": "Theek hai, maine woh hata diya. {prompt}",
    },
    "confirm.stale": {
        "en": "That value changed, so please say it again. {prompt}",
        "hinglish": "Woh value badal gayi, kripya dobara bataiye. {prompt}",
    },
    "clarify.missing_part": {
        "en": "I heard {heard}. What is the {missing}?",
        "hinglish": "Maine suna: {heard}. {missing} kya hai?",
    },
    "clarify.conflicting_values": {
        "en": "I heard {heard}. Is the {part} {options}?",
        "hinglish": "Maine suna: {heard}. {part} {options} mein se kaun "
        "sa hai?",
    },
    "clarify.digit_count": {
        "en": "I heard {count} digits for the {label}: {digits}. It needs "
        "{expected} digits. Please say it slowly, one digit at a time.",
        "hinglish": "Maine {count} digits sune ({label}): {digits}. "
        "{expected} digits chahiye. Kripya dheere dheere, ek ek digit "
        "bataiye.",
    },
    "clarify.digit_count_short": {
        "en": "I couldn't hear the last {missing} digits of the {label}; "
        "please say it slowly.",
        "hinglish": "Mujhe {label} ke aakhri {missing} digits saaf nahi "
        "sunai diye; kripya dheere bataiye.",
    },
    "clarify.digit_count_short_one": {
        "en": "I couldn't hear the last digit of the {label}; please say "
        "it slowly.",
        "hinglish": "Mujhe {label} ka aakhri digit saaf nahi sunai diya; "
        "kripya dheere bataiye.",
    },
    "clarify.unclear_audio": {
        "en": "I couldn't hear that clearly. {prompt}",
        "hinglish": "Mujhe woh saaf sunai nahi diya. {prompt}",
    },
    "clarify.contradiction": {
        "en": "That does not match what you said earlier. {prompt}",
        "hinglish": "Yeh pehle bataye gaye se match nahi karta. {prompt}",
    },
    "clarify.part.day": {"en": "day", "hinglish": "din"},
    "clarify.part.month": {"en": "month", "hinglish": "mahina"},
    "clarify.part.year": {"en": "year", "hinglish": "saal"},
    "translit.ask": {
        "en": "On the official form, this would be written as {value}. Is "
        "that correct?",
        "hinglish": "Official form par yeh {value} likha jayega. Kya yeh "
        "sahi hai?",
    },
    "translit.manual": {
        "en": "Please write your name in the official language on the "
        "official form.",
        "hinglish": "Kripya official form par apna naam official bhasha "
        "mein khud likhiye.",
    },
    "turn.single_speaker": {
        "en": "Sorry, I heard more than one voice. Could just the "
        "applicant repeat that?",
        "hinglish": "Maaf kijiye, mujhe ek se zyada awaaz sunai di. Kya "
        "sirf applicant dobara bol sakte hain?",
    },
    "turn_in_progress": {
        "en": "A voice turn is still being processed. Please wait for the "
        "reply.",
        "hinglish": "Ek voice turn abhi process ho raha hai. Kripya jawab ka "
        "intezaar kijiye.",
    },
    "session_paused": {
        "en": "This session is paused. Resume it before reviewing or "
        "approving the draft.",
        "hinglish": "Yeh session pause hai. Draft review ya approve karne se "
        "pehle ise resume kijiye.",
    },
    "silence.nudge.filled": {
        "en": "I'm waiting for your confirmation. Shall I generate your "
        "draft? Please say yes or no.",
        "hinglish": "Main aapki confirmation ka intezaar kar raha hoon. Kya "
        "main aapka draft bana doon? Haan ya na kahiye.",
    },
    "silence.nudge.unfilled": {
        "en": "Take your time. I'm still here. I was asking for your "
        "{field_label}.",
        "hinglish": "Aap araam se bataiye. Main yahin hoon. Main aapka "
        "{field_label} pooch raha tha.",
    },
    "silence.disconnect.filled": {
        "en": "Your form is saved but not submitted. I'm disconnecting the "
        "call due to inactivity. Feel free to come back anytime.",
        "hinglish": "Aapka form save hai, lekin ECI ko bheja nahi gaya hai. "
        "Inactivity ki wajah se main call disconnect kar raha hoon. Aap "
        "kabhi bhi wapas aa sakte hain.",
    },
    "silence.disconnect.unfilled": {
        "en": "Your answers so far are saved as a draft. I'm disconnecting "
        "the call due to inactivity. Feel free to come back and continue.",
        "hinglish": "Ab tak ke aapke jawab draft mein save hain. Inactivity "
        "ki wajah se main call disconnect kar raha hoon. Aap wapas aakar "
        "aage badh sakte hain.",
    },
    "silence.next_answer": {
        "en": "your next answer",
        "hinglish": "agla jawab",
    },
    "complete.ready": {
        "en": "Your FormMitra draft is ready and saved. It has not been "
        "submitted to ECI. Please verify the details and attachments on "
        "the official portal and submit the application there.",
        "hinglish": "Aapka FormMitra draft ready hai aur save ho gaya hai. "
        "Ise ECI ko bheja nahi gaya hai. Kripya official portal par "
        "details aur attachments check karke wahin apply kijiye.",
    },
    "complete.goodbye": {
        "en": "Your draft is saved. Goodbye, and good luck with your "
        "application.",
        "hinglish": "Aapka draft save hai. Alvida, aur aapke application ke "
        "liye shubhkaamnayein.",
    },
    "session.ended.user": {
        "en": "Your answers are saved as a draft. Come back anytime to "
        "continue.",
        "hinglish": "Aapke jawab draft mein save hain. Aap kabhi bhi wapas "
        "aakar aage badh sakte hain.",
    },
}


# Stream 04: romanized Hinglish for the keys that were English-only. Digits
# are spelled as words where the hi-IN voice would misread them ("Form six").
_HINGLISH: dict[str, str] = {
    "session_not_found": "Yeh draft session nahi mila.",
    "stale_revision": "Draft badal gaya hai. Refresh karke dobara koshish "
    "kijiye.",
    "stale_approval": "Approval sirf review kiye gaye revision ke liye "
    "valid hai.",
    "empty_message": "Kripya kuch boliye ya likhiye.",
    "consent_required": "Draft shuru karne se pehle aapki saaf sahmati "
    "zaroori hai.",
    "unsupported_route_start": "Pehle se enrolled voter ko Form aath ka "
    "workflow dekhna chahiye; Form six shuru nahi kiya gaya.",
    "unsupported_route": "Pehle se enrolled voter ko Form aath ka workflow "
    "dekhna chahiye.",
    "rag_agent_failed": "Form six guidance agent abhi uplabdh nahi hai.",
    "generation_cancelled": "Ek naye voice turn ne isse badal diya.",
    "manual_field": "Yeh field demo ke bahar haath se bharna hoga.",
    "triage_question": "Sahi margdarshan ke liye bataiye, kya aap pehli "
    "baar voter register kar rahe hain, ya pehle se enrolled hain aur shift "
    "ya correction chahiye?",
    "start_consent_question": "Form six pehli baar enrolment ke liye theek "
    "lagta hai. Kya main abhi aapka Form six draft shuru karoon?",
    "start_consent_phrase": "Kripya kahiye, haan, mera draft shuru karo.",
    "routed_form8": "Aapne kaha ki aap pehle se enrolled hain ya shift ya "
    "correction chahiye, isliye Form aath sahi ho sakta hai. Maine Form six "
    "draft shuru nahi kiya. Kripya official ECI portal par verify kijiye.",
    "draft_started": "Badhiya, maine aapka Form six draft shuru kar diya "
    "hai. {next}",
    "review_draft": "Chaliye draft review karte hain.",
    "continue_with": "Hum aage badh sakte hain: {prompt}",
    "saved": "Save ho gaya: {labels}.",
    "all_fields_present": "Saare zaroori demo fields bhar gaye hain. Mujhse "
    "draft review karne ko kahiye.",
    "could_not_map": "Main us jawab ko surakshit tareeke se map nahi kar "
    "paya. {prompt}",
    "ask_for_review": "Kripya review maangiye.",
    "explicit_approval_required": "Draft export approve karne ke liye "
    "current review ke baad hi haan kahiye.",
    "review_required": "Export approve karne se pehle poora current revision "
    "review kijiye.",
    "validation_blocked": "Kuch zaroori fields abhi bhi baaki hain.",
    "approval_required": "Current revision export ke liye approve nahi hua "
    "hai.",
    "draft_not_ready": "Koi approved current draft document maujood nahi "
    "hai.",
    "disclaimer": "Yeh ek independent demonstration hai. Yeh draft ECI ko "
    "bheja nahi gaya hai.",
    "field_required": "{label} zaroori hai aur ise skip nahi kiya ja sakta.",
    "unknown_field": "Anjaan field: {field_id}.",
    "paused_no_edit": "Yeh draft ruka hua hai. Jawab badalne se pehle ise "
    "dobara shuru kijiye.",
    "invalid_mode": "Anjaan mode {mode}.",
    "invalid_mode_transition": "{previous} se {mode} mein nahi ja sakte.",
    "confirm_readback": "Maine suna {heard}. Kya yeh sahi hai?",
    "session_reset": "Maine yeh draft delete kar diya hai. Aap kabhi bhi "
    "dobara shuru kar sakte hain.",
    "welcome": "Namaste, main FormMitra hoon. Main aapko government forms "
    "samajhne aur Form 6 ka draft tayaar karne mein madad karta hoon. Yeh "
    "official government portal nahi hai. Shuru karte hain. Kya aap pehli "
    "baar voter registration kar rahe hain, ya pehle se enrolled hain aur "
    "shift ya correction chahiye?",
}
for _key, _text in _HINGLISH.items():
    REPLIES[_key]["hinglish"] = _text

# Keys that stay English on purpose: fixed LLM/system text, not spoken.
UNTRANSLATED_KEYS = frozenset(
    {
        "empty_supervisor_prompt",
        "supervisor_prompt_too_long",
        "agent_fixed_boundaries",
        "agent_fixed_boundaries_form_agent",
    }
)

FIELD_PROMPTS_HI: dict[str, str] = {
    "constituency.state_ut": "Aap aam taur par kis rajya ya kendra shasit "
    "pradesh mein rehte hain?",
    "constituency.assembly_constituency_name": "Aapke Vidhan Sabha kshetra "
    "ka naam kya hai? Aap anjaan bol sakte hain aur ERO se verify kar "
    "sakte hain.",
    "name.english_first_middle": "Aapka naam English mein kya hai, jaise "
    "aapke documents par likha hai?",
    "name.english_surname": "Kya aapke naam mein surname hai? Aap bol sakte "
    "hain, koi surname nahi.",
    "name.local_first_middle": "Kripya screen par dikhaye gaye official "
    "bhasha ke spelling ko confirm kijiye.",
    "relative.relationship_type": "Aap kis rishtedaar ka naam denge: father, "
    "mother, husband, wife, legal guardian, ya guru?",
    "relative.name_english": "Us rishtedaar ka poora naam English mein kya "
    "hai?",
    "contact.phone": "Kaun sa mobile number likhna hai? Yeh optional hai, "
    "aap skip kar sakte hain.",
    "contact.email": "Kaun sa email likhna hai? Yeh optional hai, aap skip "
    "kar sakte hain.",
    "aadhaar.choice": "Is public demo mein Aadhaar number nahi liye jaate. "
    "Hum ise haath se bharne ke liye mark kar denge.",
    "gender.official_choice": "Form six mein kaun sa official option chunna "
    "hai: male, female, ya third gender?",
    "dob.date": "Aapki poori janm tithi kya hai?",
    "dob.age_proof_type": "Aap kaun sa age proof lagayenge?",
    "residence.house": "Ghar, building ya apartment ka number kya hai?",
    "residence.street": "Gali, area ya mohalla kya hai?",
    "residence.town_village": "Shehar ya gaon kaun sa hai?",
    "residence.post_office": "Post office kaun sa hai?",
    "residence.pin": "Kripya chhe PIN code ke digits ek ek karke boliye.",
    "residence.tehsil": "Tehsil, taluka ya mandal kaun sa hai?",
    "residence.district": "Zila kaun sa hai?",
    "residence.state_ut": "Rajya ya kendra shasit pradesh kaun sa hai?",
    "residence.proof_type": "Aap kaun sa residence proof lagayenge?",
    "photo.availability": "Kya aapke paas safed background wali ek haal ki "
    "bina sign ki rangeen photo hai?",
    "declaration.birthplace_town": "Aapka janm sthan, shehar ya gaon, kaun "
    "sa hai?",
    "declaration.birthplace_district": "Aapke janm sthan ka zila kaun sa "
    "hai?",
    "declaration.birthplace_state": "Aapke janm sthan ka rajya ya kendra "
    "shasit pradesh kaun sa hai?",
    "declaration.ordinary_resident_since_month": "Aap is pate par kis mahine "
    "aur saal se aam taur par rehte hain?",
    "declaration.truthful_first_time_confirmation": "Screen par likhi "
    "declaration padhne ke baad, kya aap confirm karte hain ki yeh aapka "
    "pehla enrolment hai aur details sahi hain?",
    "attestation.place": "Aap kis jagah sign ya angootha lagayenge?",
    "attestation.requires_manual_signature": "Official application par "
    "abhi bhi haath se sign ya angoothe ka nishaan zaroori hai.",
    "constituency.assembly_constituency_number": "Aapke Vidhan Sabha kshetra "
    "ka number kya hai? Aap anjaan bol sakte hain.",
    "name.local_surname": "Kripya screen par dikhaye gaye official bhasha ke "
    "surname ko confirm kijiye.",
    "relative.name_local": "Kripya us rishtedaar ke naam ka official bhasha "
    "wala spelling, jo screen par hai, confirm kijiye.",
    "contact.phone_belongs_to": "Yeh mobile number aapka apna hai ya aapke "
    "rishtedaar ka?",
    "contact.email_belongs_to": "Yeh email aapka apna hai ya aapke "
    "rishtedaar ka?",
    "dob.other_proof_name": "Age proof ke roop mein aap kaun sa doosra "
    "document lagayenge? Adhikari ise khud verify kar sakte hain.",
    "residence.other_proof_name": "Residence proof ke roop mein aap kaun sa "
    "doosra document lagayenge?",
    "residence.document_holder_relation": "Residence proof aapke naam par "
    "hai, ya mata-pita, pati-patni ya bade bachche ke naam par?",
    "disability.declared": "Kya aap divyangta ki jaankari jodna chahenge? "
    "Aap chhod bhi sakte hain.",
    "disability.category": "Kaun si shreni lagu hoti hai: chalne-phirne se "
    "jude, dekhne se jude, sunne ya bolne se jude, ya koi aur?",
    "disability.other_description": "Kripya ise kuch shabdon mein bataiye.",
    "disability.percent": "Divyangta ka pratishat kitna hai, 0 se 100 ke "
    "beech? Aap chhod sakte hain.",
    "disability.certificate_attached": "Kya aap divyangta ka praman patra "
    "lagayenge?",
    "family_member.present": "Kya aapke saath rehne wala koi parivaar ka "
    "sadasya isi pate par pehle se voter list mein hai? Aap chhod sakte hain.",
    "family_member.name": "Us parivaar ke sadasya ka naam kya hai?",
    "family_member.relationship": "Unka aapse kya rishta hai?",
    "family_member.epic_reference": "Unka EPIC number official form par haath "
    "se likhiye. Yeh demo ise nahi leta.",
    "attestation.date": "Tareekh sign karte samay likhi jaati hai. Aap ise "
    "chhod sakte hain.",
}


def field_prompt(field_id: str, style: str = "english") -> str:
    """Returns a field's spoken prompt in the reply style.

    Args:
        field_id: Id of a field in `domain.FIELD_MAP`.
        style: "english", "hinglish" or "hindi_devanagari".

    Returns:
        The Hinglish prompt for a non-English style when one exists,
        otherwise the English prompt.

    Raises:
        KeyError: `field_id` is not a known field.
    """
    from .domain import FIELD_MAP
    from .domain import PROMPTS_HI

    if style != "english" and field_id in PROMPTS_HI:
        return PROMPTS_HI[field_id]
    if style != "english" and field_id in FIELD_PROMPTS_HI:
        return FIELD_PROMPTS_HI[field_id]
    return FIELD_MAP[field_id].prompt


def reply(key: str, lang: str = "en", **params: object) -> str:
    """Looks up a reply string and fills in its parameters.

    Args:
        key: Key in REPLIES.
        lang: Language code such as "en" or "hi". A region suffix ("hi-IN")
            is ignored.
        **params: Values substituted into the template with str.format.

    Returns:
        The text in `lang`, or the English text when that translation is
        missing.

    Raises:
        KeyError: `key` has no English text.
    """
    translations = REPLIES[key]
    base = lang.split("-", 1)[0].casefold()
    template = translations.get(base) or translations["en"]
    return template.format(**params) if params else template
