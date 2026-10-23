import asyncio
from typing import Literal

from pydantic import Field

from .lab_support import initialize
from .schemas import Candidate, CompareIn, CompareOut, ErrorOut, StrictModel
from .corpus import PilotError


MCP_TOOLS = []


class ArchitectureIn(StrictModel):
    workload: Literal["stable", "changing"] = "changing"
    max_steps: int = Field(default=6, strict=True, ge=1, le=8)
    max_reads: int = Field(default=3, strict=True, ge=1, le=5)


class Measurement(StrictModel):
    candidate: Candidate
    scenario: str
    goal_met: bool
    status: str
    reason_code: str
    proposals: int
    reads: int
    mode: str


class ADROut(StrictModel):
    status: Literal["completed", "failed"]
    reason_code: str
    title: str
    requirements: list[str]
    constraints: list[str]
    alternatives: list[str]
    measurements: list[Measurement]
    decision: Candidate | None
    consequences: list[str]
    revisit_trigger: str
    limitations: list[str]


def register(app, database, compare_handler, feature_tools):
    @app.post("/architecture/compare", response_model=ADROut,
              responses={503: {"model": ErrorOut}})
    async def compare_architectures(request: ArchitectureIn):
        database().snapshot()
        scenarios = ["base", "missing-source"]
        if request.workload == "changing":
            scenarios.insert(1, "changed-reference")
        measurements = []
        timed_out = False
        try:
            async with asyncio.timeout(45):
                for scenario in scenarios:
                    try:
                        report = CompareOut.model_validate(await compare_handler(CompareIn(
                            scenario=scenario, max_reads=request.max_reads,
                            max_steps=request.max_steps)))
                    except ValueError as exc:
                        raise PilotError("AGENT_OUTPUT_INVALID") from exc
                    for row in report.results:
                        expected = "abstained" if scenario == "missing-source" else "completed"
                        measurements.append({
                            "candidate": row.candidate, "scenario": scenario,
                            "goal_met": row.status == expected,
                            "status": row.status, "reason_code": row.reason_code,
                            "proposals": row.steps, "reads": row.reads, "mode": row.mode})
        except TimeoutError:
            timed_out = True
        decision = None
        for candidate in ("lookup", "fixed-workflow", "observation-driven"):
            rows = [row for row in measurements if row["candidate"] == candidate]
            if (not timed_out and len(rows) == len(scenarios)
                    and {r["scenario"] for r in rows} == set(scenarios)
                    and all(row["goal_met"] for row in rows)):
                decision = candidate
                break
        return {
            "status": "completed" if decision else "failed",
            "reason_code": ("ARCHITECTURE_DEADLINE_EXCEEDED" if timed_out else
                            "MEASURED_CANDIDATE_SELECTED" if decision else
                            "NO_CANDIDATE_MEETS_CONTRACT"),
            "title": f"ADR: {request.workload} CCNA evidence lookup",
            "requirements": [f"Meet the explicit outcome for {scenario}" for scenario in scenarios],
            "constraints": [f"At most {request.max_steps} proposals and {request.max_reads} reads per run",
                            "Single-user local study; no device writes; original partial corpus",
                            "Select the simplest measured eligible policy"],
            "alternatives": ["Direct lookup", "Hard-coded workflow", "Observation-driven policy",
                             "Reference-following deterministic workflow (unmeasured alternative)"],
            "measurements": measurements, "decision": decision,
            "consequences": [
                "No invented latency, token cost, weighted score or scale result.",
                "The selected policy must still satisfy explicit evidence and allowance checks.",
                "This response is ephemeral; download the ADR to retain it."],
            "revisit_trigger": "A source-path contract, workload, policy, provider or allowance changes.",
            "limitations": [
                "The fixture measures a hard-coded workflow, not all possible workflows.",
                "A deterministic reference-following workflow may be a simpler viable alternative.",
                "These local measurements do not qualify production or independent learning outcomes."]}
