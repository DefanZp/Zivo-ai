from typing import Literal

from pydantic import BaseModel, Field


class ProductAgentResponse(BaseModel):
    """Structured response from Product Agent."""

    status: Literal[
        "found",
        "multiple_candidates",
        "not_found",
        "verification_failed"
    ]

    message: str

    candidate_ids: list[int] = Field(
        default_factory=list
    )

    selected_product_id: int | None = None