# FormMitra

**Government forms. Human conversations.**

FormMitra is a voice assistant that helps people fill out government forms just
by talking. It asks one question at a time, answers doubts along the way, and
prepares a ready draft that the user submits on the official portal. This
version supports **ECI Form 6**, the voter registration form for first-time
voters.

> FormMitra is an independent project. It is not an Election Commission of
> India service, it never submits an application, and it makes no official
> decision about eligibility.

## The problem

Government forms are written for officials, not for the people who fill them.
Form 6 asks for details in a fixed order, uses terms like "Assembly
constituency" without explaining them, and assumes the applicant is
comfortable with a website. Many first-time voters, older citizens and people
who are less familiar with technology give up or make mistakes.

## What FormMitra does

The user simply talks. FormMitra:

- **Leads the conversation.** It checks whether Form 6 is the right form,
  then asks one clear question at a time.
- **Understands natural speech.** "First December two thousand" becomes a
  date, "five six double zero double six" becomes a PIN code, and "my father
  Ravi Kumar" fills both the relation and the name.
- **Reads back what matters.** Names are spelled out letter by letter for
  confirmation, so a misheard name never reaches the form.
- **Answers questions mid-form.** Asked "How do I find my Assembly
  constituency?", it answers from a reviewed FAQ built from the official ECI
  guidelines, then returns to the same question.
- **Shows the form filling live.** The real form layout fills in on screen as
  the user speaks: values awaiting a "yes" in amber, confirmed values in blue,
  and the current question highlighted.
- **Speaks English and Hinglish.** It follows the language the user speaks.
- **Hands over a draft, not a submission.** The finished form is exported as
  a PDF for the user to check, attach documents to, and submit on the
  official portal.

### A conversation

> **FormMitra:** Namaste, I am FormMitra. Are you registering as a voter for
> the first time, or are you already enrolled?
>
> **User:** First time.
>
> **FormMitra:** What is your full name, as written on your documents?
>
> **User:** Ravi Kumar.
>
> **FormMitra:** I heard Ravi Kumar, spelled R-A-V-I K-U-M-A-R. Is that
> correct?
>
> **User:** Yes. … How do I know my Assembly constituency?
>
> **FormMitra:** You can find it on the ECI voters portal using your PIN code,
> or ask your Booth Level Officer. What is your Assembly constituency?

## How it works

```
Browser mic ──WebRTC──▶ Speech-to-text ──▶ Agent ──▶ Form engine ──▶ Form state
                        (Sarvam Saaras)      │        (validates      (revisioned)
                                             │         every write)        │
Browser audio ◀──────── Text-to-speech ◀─────┘                            ▼
                        (Sarvam Bulbul)                          Live preview, PDF
```

- **Voice pipeline.** The browser streams audio over WebRTC to a
  [Pipecat](https://github.com/pipecat-ai/pipecat) pipeline with Sarvam's
  Saaras speech-to-text and Bulbul text-to-speech, both built for Indian
  languages and accents.
- **Agent with guarded tools.** A LangGraph agent leads the conversation. It
  can change the form only through a small set of tools (propose a value,
  confirm, correct, look up the FAQ, review, approve the draft), never by
  writing directly.
- **Deterministic form engine.** Every value is normalized and validated by
  plain code before it is saved: date formats, PIN codes, states, required
  fields and conditional fields. The model interprets speech; the engine
  decides what is stored.
- **Grounded answers.** Questions are answered only from a curated FAQ built
  from the official Form 6 guidelines. When the FAQ does not cover something,
  FormMitra says so and points to the ECI portal.
- **Built for real conversations.** Simple answers like "Male" are saved
  instantly without calling the model, fixed questions play from pre-rendered
  audio, the welcome plays while the call connects, the microphone pauses
  while FormMitra speaks, and a gentle nudge follows a long silence.

### Safe by design

- **Consent first.** No draft exists until the user confirms a first-time
  registration. Users who are already enrolled are pointed to Form 8.
- **Revision-safe approval.** The draft is generated only after a review, and
  any later change cancels the approval.
- **No sensitive identifiers.** Aadhaar and EPIC numbers are never collected.
- **Privacy.** Raw audio is never stored.
- **Clear boundaries.** FormMitra never claims to be a government service,
  never submits on the user's behalf, and never makes eligibility decisions.

## Forms

- **Voter registration (simplified):** an eleven-question, one-page form
  drawn from Form 6, used for quick walkthroughs.
- **ECI Form 6 (full):** every field of the official form, filled onto the
  official PDF layout.

The engine is built around a form definition, so other government forms can
be added the same way.

## Built with

Python, FastAPI, Pipecat, Sarvam AI (Saaras v4 speech-to-text, Bulbul v4
text-to-speech), LangGraph, Azure OpenAI, SQLite, React and TypeScript.

## Sources

The FAQ and form layout come from reviewed copies of the official documents:

- [ECI Form 6](https://voters.eci.gov.in/formspdf/Form_6_English.pdf)
- [ECI Form 6 guidelines](https://voters.eci.gov.in/guidelines/Form-6_en.pdf)
- [ECI voters portal](https://voters.eci.gov.in/)

## Limitations and next steps

- Only Form 6 can be filled today; next are more forms (such as Form 8 for
  address changes) and more Indian languages.
- Documents, eligibility, photo and signature are not verified; the applicant
  completes and submits the form on the official portal.
- Live voice works best on a stable connection.
