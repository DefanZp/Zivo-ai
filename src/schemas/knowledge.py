from typing import Literal

from pydantic import BaseModel, Field


KnowledgeStatus = Literal[
    "answered",
    "partially_answered",
    "not_found",
]


class KnowledgeAgentResponse(BaseModel):
    status: KnowledgeStatus = Field(
        description=(
            "Whether the retrieved policy documents "
            "fully answer the user's question."
        )
    )

    answer: str = Field(
        description=(
            "A concise answer based only on the "
            "retrieved policy documents."
        )
    )

    documented_points: list[str] = Field(
        default_factory=list,
        description=(
            "Policy details explicitly supported "
            "by the retrieved documents."
        ),
    )

    missing_information: list[str] = Field(
        default_factory=list,
        description=(
            "Requested details that are not documented "
            "or cannot be confirmed from the retrieved documents."
        ),
    )