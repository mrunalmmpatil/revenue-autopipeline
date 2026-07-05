"""The planner decision ladder.

For each plan the ladder is:

  1. LLM disabled (kill switch)          -> fallback, reason=llm_disabled
  2. No API key resolvable               -> fallback, reason=no_api_key
  3. LLM call -> parse -> Pydantic -> semantic checks
       any failure -> ONE corrective retry with the errors quoted
  4. Retry also fails / transport error  -> fallback with the precise reason

The rule engine (agent/fallback.py) produces the identical Pydantic type, so
downstream stages never know or care which source won — they read the
PlanProvenance if they want to display it. The pipeline never hard-fails
because of the LLM (G2).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from autopipeline.agent import fallback
from autopipeline.agent.client import LLMClient, LLMError
from autopipeline.agent.prompts import (
    cleaning_plan_prompts,
    corrective_user_message,
    modeling_plan_prompts,
)
from autopipeline.config import LLMConfig
from autopipeline.schemas import (
    CleaningPlan,
    DataProfile,
    FallbackReason,
    ModelingPlan,
    PlanProvenance,
    validate_cleaning_plan,
    validate_modeling_plan,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # initial call + one corrective retry (NFR-4)

PlanT = TypeVar("PlanT", bound=BaseModel)


def extract_json(text: str) -> dict:
    """Parse the first JSON object out of an LLM response, tolerating fences."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the response.")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Response JSON is not an object.")
    return parsed


def _validation_error_lines(exc: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
    ]


def run_ladder(
    plan_type: type[PlanT],
    prompts: tuple[str, str],
    semantic_validator: Callable[[PlanT], list[str]],
    llm: LLMConfig,
    client: LLMClient | None = None,
) -> tuple[PlanT | None, PlanProvenance]:
    """Run the LLM ladder for one plan type.

    Returns ``(plan, provenance)`` on success or ``(None, provenance)`` when
    the caller must fall back to the rule engine.
    """
    if not llm.enabled:
        logger.info("%s: LLM disabled by config, using fallback", plan_type.__name__)
        return None, PlanProvenance(source="fallback", fallback_reason="llm_disabled")
    if client is None:
        if llm.resolve_api_key() is None:
            logger.info("%s: no API key, using fallback", plan_type.__name__)
            return None, PlanProvenance(source="fallback", fallback_reason="no_api_key")
        client = LLMClient(llm)

    system, original_user = prompts
    models = [llm.model] + ([llm.fallback_model] if llm.fallback_model else [])
    raw = ""
    attempts = 0
    reason: FallbackReason = "invalid_json"
    last_model = models[0]

    for model in models:
        last_model = model
        user = original_user  # corrective context does not carry across models
        for _ in range(MAX_ATTEMPTS):
            attempts += 1
            try:
                raw = client.complete(system, user, model=model)
            except LLMError as exc:
                # all transport failures (timeouts, connection, HTTP, rate limits)
                # share the "timeout" reason — no corrective retry can fix them,
                # so move straight on to the next model (if any)
                logger.warning("%s via %s: %s", plan_type.__name__, model, exc)
                reason = "timeout"
                break

            errors: list[str] = []
            try:
                payload = extract_json(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                errors = [f"Response is not valid JSON: {exc}"]
                reason = "invalid_json"
            else:
                try:
                    plan = plan_type.model_validate(payload)
                except ValidationError as exc:
                    errors = _validation_error_lines(exc)
                    reason = "validation_failed"
                else:
                    errors = semantic_validator(plan)
                    reason = "semantic_check_failed"
                    if not errors:
                        logger.info(
                            "%s accepted from %s (call %d)",
                            plan_type.__name__,
                            model,
                            attempts,
                        )
                        return plan, PlanProvenance(
                            source="llm",
                            llm_model_id=model,
                            attempts=attempts,
                            raw_response=raw,
                        )

            logger.warning(
                "%s via %s rejected: %s", plan_type.__name__, model, "; ".join(errors)
            )
            user = corrective_user_message(original_user, raw, errors)

    return None, PlanProvenance(
        source="fallback",
        llm_model_id=last_model,
        attempts=attempts,
        fallback_reason=reason,
        raw_response=raw or None,
    )


def plan_cleaning(
    profile: DataProfile,
    llm: LLMConfig,
    user_target: str | None = None,
    business_context: str | None = None,
    client: LLMClient | None = None,
) -> tuple[CleaningPlan, PlanProvenance]:
    def semantic(plan: CleaningPlan) -> list[str]:
        errors = validate_cleaning_plan(plan, profile)
        if user_target and plan.target_column != user_target:
            errors.append(
                f"target_column must be '{user_target}' as required by the user "
                f"(got '{plan.target_column}')."
            )
        return errors

    plan, provenance = run_ladder(
        CleaningPlan,
        cleaning_plan_prompts(
            profile,
            business_context=business_context,
            user_target=user_target,
            send_samples=llm.send_sample_rows,
        ),
        semantic,
        llm,
        client=client,
    )
    if plan is None:
        plan = fallback.build_cleaning_plan(profile, user_target)
    return plan, provenance


def plan_modeling(
    profile: DataProfile,
    llm: LLMConfig,
    business_context: str | None = None,
    client: LLMClient | None = None,
) -> tuple[ModelingPlan, PlanProvenance]:
    plan, provenance = run_ladder(
        ModelingPlan,
        modeling_plan_prompts(
            profile,
            business_context=business_context,
            send_samples=llm.send_sample_rows,
        ),
        lambda p: validate_modeling_plan(p, profile),
        llm,
        client=client,
    )
    if plan is None:
        plan = fallback.build_modeling_plan(profile)
    return plan, provenance
