import asyncio
import json
from datetime import date

import pytest
from fastapi import HTTPException

from agents import (
    AgentFinding,
    ChiefLegalIntelligenceAgent,
    CounterargumentAnalysisAgent,
    CrossExaminationAgent,
    EvidenceIntelligenceAgent,
    IndianLegalResearchAgent,
    LegalVerificationAgent,
    detect_jurisdiction,
    orchestrate_analysis,
)


def _finding_json(**overrides) -> str:
    payload = {
        "issue": "Employment dispute",
        "jurisdiction": "Karnataka",
        "summary": "The provided passages and evidence need to be read together.",
        "documented_facts": ["The uploaded notice is dated 2026-10-12 [D1]."],
        "reported_claims": ["The user reports a dispute."],
        "hypothetical_arguments": ["The other party may dispute the timeline."],
        "missing_facts": ["The notice delivery date is unknown."],
        "conflicts": ["The user reports one date and the document shows another."],
        "citations": ["S1", "D1"],
        "next_question": "When did you receive the notice?",
    }
    payload.update(overrides)
    return json.dumps(payload)


def _source() -> dict[str, object]:
    return {
        "id": "S1",
        "name": "Official Act",
        "url": "https://www.indiacode.nic.in/handle/act",
        "jurisdiction": "India (central)",
        "verified_on": date.today().isoformat(),
        "locators": ["Page 4"],
    }


def test_jurisdiction_detector_does_not_match_state_names_inside_other_words() -> None:
    assert detect_jurisdiction("This is my goal.") is None
    assert detect_jurisdiction("The agreement was signed in Karnataka.") == "Karnataka"


def test_indian_research_agent_returns_structured_findings() -> None:
    calls = []

    async def provider(history, **kwargs):
        calls.append(kwargs["agent_instruction"])
        return _finding_json(summary="Section 5 is supported by [S1].", citations=["S1"])

    result = asyncio.run(IndianLegalResearchAgent().analyze(
        question="What does this provision mean?",
        history=[],
        legal_context="[S1] Official Act: Section 5 text.",
        private_context="",
        sources=[_source()],
        explanation_mode="simple",
        provider_call=provider,
    ))

    assert result.summary.startswith("Section 5")
    assert result.citations == ["S1"]
    assert "Indian Legal Research Agent" in calls[0]


def test_evidence_agent_analyzes_only_authorized_document_passages() -> None:
    async def provider(history, **kwargs):
        assert "[D1]" in kwargs["private_context"]
        assert kwargs["legal_context"] == ""
        return _finding_json(
            summary="The document records a notice date.",
            documented_facts=["Notice date: 2026-10-12 [D1]."],
            reported_claims=["The user says the notice arrived later."],
            citations=["D1"],
        )

    result = asyncio.run(EvidenceIntelligenceAgent().analyze(
        question="Check this notice date",
        history=[],
        legal_context="",
        private_context="[D1] User notice: dated 2026-10-12",
        sources=[],
        explanation_mode="simple",
        provider_call=provider,
    ))

    assert "notice date" in result.summary
    assert result.citations == ["D1"]


def test_evidence_agent_parses_json_surrounded_by_explanatory_text() -> None:
    async def provider(history, **kwargs):
        response_format = kwargs["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["strict"] is True
        return "Structured result:\n```json\n" + _finding_json(summary="The document records one payment.") + "\n```"

    result = asyncio.run(EvidenceIntelligenceAgent().analyze(
        question="Review the payment document",
        history=[],
        legal_context="",
        private_context="[D1] Payment record",
        sources=[],
        explanation_mode="simple",
        provider_call=provider,
    ))

    assert result.summary == "The document records one payment."


def test_counterargument_agent_labels_alternative_interpretations_hypothetical() -> None:
    async def provider(history, **kwargs):
        assert "strongest plausible interpretation as a hypothetical" in kwargs["agent_instruction"]
        return _finding_json(
            hypothetical_arguments=["The other party may dispute delivery [S1]."],
            citations=["S1"],
        )

    result = asyncio.run(CounterargumentAnalysisAgent().analyze(
        question="The notice was late.",
        history=[],
        legal_context="[S1] Official text",
        private_context="",
        sources=[_source()],
        explanation_mode="simple",
        provider_call=provider,
    ))

    assert result.hypothetical_arguments == ["The other party may dispute delivery [S1]."]


def test_verification_agent_rejects_mismatched_jurisdiction_and_unsupported_sections() -> None:
    source = _source()
    source["jurisdiction"] = "Maharashtra"
    finding = AgentFinding(
        summary="Section 99 grants relief [S1].",
        citations=["S1", "S9"],
    )

    verification, verified = LegalVerificationAgent.verify(
        sources=[source],
        legal_context="[S1] Section 5 source text.",
        private_context="",
        research=finding,
        other_findings=[],
        question="This happened in Karnataka.",
    )

    assert verified == []
    assert verification.rejected_source_ids == ["S1"]
    assert verification.unsupported_provisions == ["Section 99"]
    assert finding.citations == []


def test_verification_marks_old_source_checks_as_uncertain() -> None:
    source = _source()
    source["verified_on"] = "2024-01-01"
    verification, verified = LegalVerificationAgent.verify(
        sources=[source],
        legal_context="[S1] Official Act: Section 5 text.",
        private_context="",
        research=None,
        other_findings=[],
        question="A central law question",
    )

    assert verified == [source]
    assert verification.stale_source_ids == ["S1"]
    assert any("current validity is uncertain" in warning for warning in verification.warnings)


def test_chief_agent_synthesizes_findings_without_leaking_internal_reasoning() -> None:
    captured = {}

    async def provider(history, **kwargs):
        captured.update(kwargs)
        return "Here is the balanced summary."

    answer = asyncio.run(ChiefLegalIntelligenceAgent().synthesize(
        question="Review the dispute",
        history=[],
        findings=[AgentFinding(summary="The evidence is mixed.")],
        verification=LegalVerificationAgent.verify(
            sources=[],
            legal_context="",
            private_context="",
            research=None,
            other_findings=[],
            question="Review the dispute",
        )[0],
        legal_context="",
        private_context="",
        sources=[],
        risk_flags=[],
        mode="council",
        explanation_mode="simple",
        scenario="",
        query_context="",
        provider_call=provider,
    ))

    assert answer == "Here is the balanced summary."
    assert "Do not reveal hidden reasoning" in captured["agent_instruction"]


def test_council_skips_specialists_for_a_simple_question() -> None:
    calls = []

    async def provider(history, **kwargs):
        calls.append(kwargs.get("agent_instruction", ""))
        return "A short, general explanation."

    result = asyncio.run(orchestrate_analysis(
        question="What is a lease?",
        history=[{"role": "user", "content": "What is a lease?"}],
        legal_context="",
        private_context="",
        sources=[],
        mode="council",
        explanation_mode="simple",
        scenario="",
        query_context="No source excerpt was retrieved.",
        provider_call=provider,
    ))

    assert len(calls) == 1
    assert "no additional specialist agents" in result.answer
    assert all(stage.status == "skipped" for stage in result.stages if stage.name == "Specialist agents")


def test_council_coordinates_specialists_verification_and_chief() -> None:
    calls = []

    async def provider(history, **kwargs):
        instruction = kwargs["agent_instruction"]
        calls.append(instruction)
        if "Return one valid JSON object only" in instruction:
            if "Indian Legal Research Agent" in instruction:
                return _finding_json(summary="Section 5 is stated in [S1].", citations=["S1"])
            if "Evidence Intelligence Agent" in instruction:
                return _finding_json(
                    summary="The uploaded document records a notice date [D1].",
                    documented_facts=["Notice dated 2026-10-12 [D1]."],
                    citations=["D1"],
                )
            if "Counterargument Analysis Agent" in instruction:
                return _finding_json(hypothetical_arguments=["Delivery may be disputed."], citations=["S1"])
            raise AssertionError("Unexpected specialist role")
        return "A balanced answer grounded in [S1] and [D1]."

    result = asyncio.run(orchestrate_analysis(
        question="My employer sent a notice about a disputed contract and damages; what should I do?",
        history=[{"role": "user", "content": "My employer sent a notice about a disputed contract and damages; what should I do?"}],
        legal_context="[S1] Official Act (India (central); Page 4):\nSection 5 text.",
        private_context="[D1] User notice (unverified):\nNotice dated 2026-10-12.",
        sources=[_source()],
        mode="council",
        explanation_mode="detailed",
        scenario="",
        query_context="The state is unknown.",
        provider_call=provider,
    ))

    assert len(calls) == 4
    assert [finding.issue for finding in result.findings[:2]] == ["Employment dispute", "Employment dispute"]
    assert result.verification is not None
    assert result.verification.verified_source_ids == ["S1"]
    assert result.findings[1].conflicts
    assert "Chief synthesis" in result.answer
    assert result.stages[-1].name == "Chief synthesis"


def test_cross_examination_asks_one_non_repeated_question() -> None:
    async def provider(history, **kwargs):
        return _finding_json(next_question="Which state are you in?")

    result = asyncio.run(orchestrate_analysis(
        question="Continue",
        history=[
            {"role": "assistant", "content": "One question at a time: Which state are you in?\n\nAnalysis completed: missing-fact review."},
            {"role": "user", "content": "I am in Karnataka."},
            {"role": "user", "content": "Continue"},
        ],
        legal_context="",
        private_context="",
        sources=[],
        mode="cross_examination",
        explanation_mode="simple",
        scenario="",
        query_context="",
        provider_call=provider,
    ))

    assert result.answer.count("?") == 1
    assert "Which state are you in?" not in result.answer
    assert "missing-fact review" in result.answer


def test_what_if_waits_for_a_hypothetical_fact_without_calling_the_provider() -> None:
    async def provider(history, **kwargs):
        raise AssertionError("Provider should not be called before a hypothetical is supplied")

    result = asyncio.run(orchestrate_analysis(
        question="Would this change the analysis?",
        history=[],
        legal_context="",
        private_context="",
        sources=[],
        mode="what_if",
        explanation_mode="simple",
        scenario="",
        query_context="",
        provider_call=provider,
    ))

    assert "hypothetical fact" in result.answer
    assert result.stages[-1].status == "skipped"


def test_what_if_result_is_explicitly_labeled_hypothetical() -> None:
    async def provider(history, **kwargs):
        instruction = kwargs["agent_instruction"]
        if "Return one valid JSON object only" in instruction:
            return _finding_json()
        return "The changed fact may affect what documents matter."

    result = asyncio.run(orchestrate_analysis(
        question="Would that change the analysis?",
        history=[],
        legal_context="",
        private_context="",
        sources=[],
        mode="what_if",
        explanation_mode="simple",
        scenario="Assume there is a signed agreement.",
        query_context="",
        provider_call=provider,
    ))

    assert result.answer.startswith("Hypothetical analysis (assuming: Assume there is a signed agreement.)")


def test_risk_radar_flags_deadline_and_missing_source_without_outcome_prediction() -> None:
    captured = {}

    async def provider(history, **kwargs):
        captured["message"] = history[-1]["content"]
        return "Check the deadline with a qualified lawyer."

    result = asyncio.run(orchestrate_analysis(
        question="I received a notice with a deadline tomorrow.",
        history=[{"role": "user", "content": "I received a notice with a deadline tomorrow."}],
        legal_context="",
        private_context="",
        sources=[],
        mode="risk_radar",
        explanation_mode="professional",
        scenario="",
        query_context="",
        provider_call=provider,
    ))

    assert "potentially time-sensitive" in captured["message"]
    assert "success probability" not in captured["message"]
    assert any(stage.name == "Legal Risk Radar" and stage.status == "completed" for stage in result.stages)


def test_provider_failure_is_not_converted_to_a_fake_answer() -> None:
    async def provider(history, **kwargs):
        raise HTTPException(status_code=503, detail="AI provider unavailable")

    with pytest.raises(HTTPException) as error:
        asyncio.run(orchestrate_analysis(
            question="What is a lease?",
            history=[{"role": "user", "content": "What is a lease?"}],
            legal_context="",
            private_context="",
            sources=[],
            mode="standard",
            explanation_mode="simple",
            scenario="",
            query_context="",
            provider_call=provider,
        ))

    assert error.value.status_code == 503
    assert error.value.detail == "AI provider unavailable"


def test_standard_answer_drops_unverified_provision_references() -> None:
    async def provider(history, **kwargs):
        return "Section 99 grants relief [S1].\nSection 5 appears in the source [S1]."

    result = asyncio.run(orchestrate_analysis(
        question="Explain the provision.",
        history=[{"role": "user", "content": "Explain the provision."}],
        legal_context="[S1] Official Act: Section 5 text.",
        private_context="",
        sources=[_source()],
        mode="standard",
        explanation_mode="simple",
        scenario="",
        query_context="",
        provider_call=provider,
    ))

    assert "Section 99" not in result.answer
    assert "Section 5" in result.answer
    assert "could not be confirmed" in result.answer
