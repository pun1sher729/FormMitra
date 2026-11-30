from __future__ import annotations

import io

from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend.app.main import app


def mutation(revision: int, key: str, **extra: object) -> dict[str, object]:
    return {
        "turn_id": key,
        "idempotency_key": key,
        "expected_revision": revision,
        **extra,
    }


def new_session(client: TestClient) -> dict[str, object]:
    response = client.post("/api/sessions")
    assert response.status_code == 201
    return response.json()


def test_explore_is_read_only_and_existing_voter_is_routed() -> None:
    with TestClient(app) as client:
        state = new_session(client)
        session_id = state["session_id"]
        answer = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(
                0, "aadhaar-question", message="Is Aadhaar compulsory?"
            ),
        )
        assert answer.status_code == 200
        payload = answer.json()
        assert payload["source"]["id"] == "aadhaar-optionality"
        assert payload["state"]["values"] == {}
        assert payload["state"]["mode"] == "EXPLORE"
        assert (
            "are you registering as a voter for the first time"
            in payload["reply"]
        )

        routed = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(
                0,
                "route-existing",
                message="I was already registered and shifted to Bangalore",
            ),
        )
        assert routed.status_code == 200
        assert routed.json()["state"]["mode"] == "ROUTED_ELSEWHERE"
        blocked = client.post(
            f"/api/sessions/{session_id}/consent-start",
            json=mutation(0, "bad-start", consent=True),
        )
        assert blocked.status_code == 400
        assert blocked.json()["code"] == "UNSUPPORTED_ROUTE"


def test_voice_first_triage_consent_and_rag_resume_flow() -> None:
    with TestClient(app) as client:
        state = new_session(client)
        session_id = state["session_id"]

        triage = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(
                0,
                "first-time",
                message="I am registering for the first time",
            ),
        )
        assert triage.status_code == 200
        # A first-time voter's draft starts at once: no consent question.
        assert triage.json()["mode"] == "FILL"
        assert "Should I start" not in triage.json()["reply"]
        assert "Which state or Union Territory" in triage.json()["reply"]
        assert triage.json()["state"]["values"] == {}

        help_overlay = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(0, "aadhaar-help", message="Is Aadhaar mandatory?"),
        )
        assert help_overlay.status_code == 200
        assert help_overlay.json()["agent_mode"] == "retrieval_only"
        assert (
            "We can continue: Which state or Union Territory"
            in help_overlay.json()["reply"]
        )


def test_consent_revision_idempotency_review_and_export() -> None:
    with TestClient(app) as client:
        state = new_session(client)
        session_id = state["session_id"]
        no_consent = client.post(
            f"/api/sessions/{session_id}/consent-start",
            json=mutation(0, "no-consent", consent=False),
        )
        assert no_consent.status_code == 400

        started = client.post(
            f"/api/sessions/{session_id}/consent-start",
            json=mutation(0, "start", consent=True),
        )
        assert started.status_code == 200
        assert started.json()["mode"] == "FILL"

        values = {
            "constituency.state_ut": "Karnataka",
            "constituency.assembly_constituency_name": "Demo Constituency",
            "name.english_first_middle": "Ravi Dev",
            "name.english_surname": "Kiran",
            "relative.relationship_type": "mother",
            "relative.name_english": "Asha Kiran",
            "gender.official_choice": "male",
            "dob.date": "2001-06-08",
            "dob.age_proof_type": "indian_passport",
            "residence.house": "42",
            "residence.street": "Demo Road",
            "residence.town_village": "Bengaluru",
            "residence.pin": "560068",
            "residence.district": "Bengaluru Urban",
            "residence.state_ut": "Karnataka",
            "residence.proof_type": "registered_rent_lease",
            "photo.availability": "yes",
            "declaration.birthplace_town": "Mysuru",
            "declaration.birthplace_district": "Mysuru",
            "declaration.birthplace_state": "Karnataka",
            "declaration.ordinary_resident_since_month": "June 2020",
            "declaration.truthful_first_time_confirmation": "confirmed",
            "attestation.place": "Bengaluru",
        }
        text = "; ".join(f"{field}={value}" for field, value in values.items())
        saved = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(0, "fill-all", message=text),
        )
        assert saved.status_code == 200
        # High-risk values are held as candidates until the user says yes.
        # The declaration is itself a yes, so it is saved straight away.
        held = saved.json()
        assert len(held["state"]["candidates"]) == len(values) - 2
        assert "declaration.truthful_first_time_confirmation" in (
            held["state"]["values"]
        )
        assert "name.english_surname" not in held["state"]["values"]
        assert held["state"]["awaiting"].startswith("confirm:")
        saved = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(held["revision"], "confirm-all", message="yes"),
        )
        assert saved.status_code == 200
        saved_body = saved.json()
        revision = saved_body["revision"]
        assert revision == len(values)
        # No Sarvam key in tests: the official-language name is manual.
        leftover = saved_body["state"]["candidates"]
        assert set(leftover) <= {
            "name.local_first_middle",
            "relative.name_local",
        }
        assert all(
            c["ambiguity"]["kind"] == "manually_required"
            for c in leftover.values()
        )
        assert (
            saved_body["state"]["progress"]["complete"]
            == saved_body["state"]["progress"]["required"]
        )

        duplicate = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(0, "fill-all", message=text),
        )
        assert duplicate.status_code == 200
        # The replay returns the first (cached) response, not a new commit.
        assert duplicate.json()["revision"] == held["revision"]

        stale = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(0, "stale", message="name.english_surname=Wrong"),
        )
        assert stale.status_code == 409
        assert stale.json()["code"] == "STALE_REVISION"

        review = client.post(
            f"/api/sessions/{session_id}/review",
            json=mutation(revision, "review"),
        )
        assert review.status_code == 200
        assert review.json()["can_approve"] is True
        assert all(
            issue["level"] != "blocking" for issue in review.json()["issues"]
        )

        approved = client.post(
            f"/api/sessions/{session_id}/approve-export",
            json=mutation(revision, "approve", approved=True),
        )
        assert approved.status_code == 200
        assert approved.json()["state"]["mode"] == "DRAFT_READY"
        pdf = client.get(f"/api/sessions/{session_id}/draft.pdf")
        exported_json = client.get(f"/api/sessions/{session_id}/draft.json")
        assert pdf.status_code == 200
        assert pdf.content.startswith(b"%PDF")
        pages = PdfReader(io.BytesIO(pdf.content)).pages
        official = pages[0].extract_text()
        assert "Application Form for New Voters" in official
        assert "Demo Road" in official and "Demo Constituency" in official
        assert "Mysuru" in pages[1].extract_text()
        assert len(pages) == 2  # Only the official form.
        assert exported_json.status_code == 200
        assert (
            exported_json.json()["status"] == "DRAFT_NOT_OFFICIALLY_SUBMITTED"
        )

        proposed = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(
                revision, "correct-name", message="name.english_surname=Kumar"
            ),
        )
        assert proposed.status_code == 200
        assert proposed.json()["revision"] == revision
        assert proposed.json()["state"]["values"]["name.english_surname"] == (
            "Kiran"
        )
        edited = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(revision, "confirm-name", message="yes"),
        )
        assert edited.status_code == 200
        new_revision = edited.json()["revision"]
        assert new_revision == revision + 1
        assert edited.json()["state"]["approval_revision"] is None
        assert (
            client.get(f"/api/sessions/{session_id}/draft.pdf").status_code
            == 404
        )


def test_ambiguous_high_risk_value_is_not_committed() -> None:
    with TestClient(app) as client:
        state = new_session(client)
        session_id = state["session_id"]
        client.post(
            f"/api/sessions/{session_id}/consent-start",
            json=mutation(0, "start-ambiguous", consent=True),
        )
        response = client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(0, "bad-dob", message="dob.date=8 June 2015 or 2016"),
        )
        assert response.status_code == 200
        body = response.json()
        assert "dob.date" not in body["state"]["values"]
        candidate = body["state"]["candidates"]["dob.date"]
        assert candidate["ambiguity"]["kind"] == "conflicting_values"
        assert candidate["ambiguity"]["options"] == [2015, 2016]
        assert body["next_action"] == "clarify"
        assert body["ui_events"][0]["type"] == "clarification_needed"


def test_voice_failure_is_explicit_without_credentials() -> None:
    with TestClient(app) as client:
        state = new_session(client)
        welcome = client.get("/api/voice/welcome.mp3")
        assert welcome.status_code == 503
        assert welcome.json()["code"] == "VOICE_CREDENTIALS_REQUIRED"
        response = client.post(
            "/api/offer",
            json={
                "sdp": "not-used",
                "type": "offer",
                "session_id": state["session_id"],
            },
        )
        assert response.status_code == 503
        assert response.json()["code"] == "VOICE_CREDENTIALS_REQUIRED"


def test_webrtc_offer_accepts_pipecat_request_data_envelope() -> None:
    with TestClient(app) as client:
        state = new_session(client)
        response = client.post(
            "/api/offer",
            json={
                "sdp": "not-used",
                "type": "offer",
                "pc_id": None,
                "restart_pc": False,
                "requestData": {"session_id": state["session_id"]},
            },
        )
        assert response.status_code == 503
        assert response.json()["code"] == "VOICE_CREDENTIALS_REQUIRED"


def test_webrtc_patch_accepts_pipecat_ice_candidate_shape() -> None:
    with TestClient(app) as client:
        response = client.patch(
            "/api/offer",
            json={
                "pc_id": "missing-test-peer",
                "candidates": [
                    {
                        "candidate": "",
                        "sdp_mid": "0",
                        "sdp_mline_index": 0,
                    }
                ],
            },
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "Peer connection not found"


def test_agent_studio_architecture_and_session_prompt() -> None:
    with TestClient(app) as client:
        architecture = client.get("/api/agent/architecture")
        assert architecture.status_code == 200
        architecture_body = architecture.json()
        assert architecture_body["framework"] == "LangGraph"
        assert architecture_body["pattern"] == "ReAct"
        assert architecture_body["tools"] == ["retrieve_form6_faq"]
        assert architecture_body["knowledge_document"]["chunk_count"] == 12

        state = new_session(client)
        session_id = state["session_id"]
        current = client.get(f"/api/sessions/{session_id}/agent-config")
        assert current.status_code == 200
        assert current.json()["is_custom"] is False

        updated = client.post(
            f"/api/sessions/{session_id}/supervisor-prompt",
            json=mutation(
                0,
                "custom-prompt",
                supervisor_prompt=(
                    "You are a concise FormMitra supervisor. Always retrieve reviewed "
                    "Form 6 evidence before answering."
                ),
            ),
        )
        assert updated.status_code == 200
        assert updated.json()["is_custom"] is True
        persisted = client.get(
            f"/api/sessions/{session_id}/agent-config"
        ).json()
        assert persisted["supervisor_prompt"].startswith("You are a concise")


def test_official_form_preview_shows_heard_then_confirmed_values() -> None:
    with TestClient(app) as client:
        session_id = new_session(client)["session_id"]
        client.post(
            f"/api/sessions/{session_id}/consent-start",
            json=mutation(0, "start", consent=True),
        )
        revision = client.get(f"/api/sessions/{session_id}").json()["revision"]
        client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(revision, "pin", message="residence.pin=605007"),
        )

        def pin_marks() -> list[dict[str, object]]:
            preview = client.get(f"/api/sessions/{session_id}/form-preview")
            assert preview.status_code == 200
            return [
                mark
                for mark in preview.json()["marks"]
                if mark["field_id"] == "residence.pin"
            ]

        assert [(m["text"], m["status"]) for m in pin_marks()] == [
            ("605007", "candidate")
        ]
        revision = client.get(f"/api/sessions/{session_id}").json()["revision"]
        client.post(
            f"/api/sessions/{session_id}/messages",
            json=mutation(revision, "yes", message="yes"),
        )
        assert [m["status"] for m in pin_marks()] == ["confirmed"]
        page = client.get("/api/official-form/pages/1.png")
        assert page.status_code == 200
        assert page.content.startswith(b"\x89PNG")
        assert client.get("/api/official-form/pages/3.png").status_code == 404
