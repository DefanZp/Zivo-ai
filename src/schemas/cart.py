from typing import Literal

from pydantic import BaseModel, Field


# ========================================
# CART OPERATION
# ========================================

CartOperation = Literal[
    "view_cart",
    "add_to_cart",
    "increase_quantity",
    "decrease_quantity",
    "remove_from_cart",
    "clear_cart",
]


# ========================================
# CART STATUS
# ========================================

CartStatus = Literal[
    "success",
    "authentication_required",
    "forbidden",
    "rejected",
    "not_found",
    "validation_error",
    "no_product_selected",
    "service_timeout",
    "result_unknown",
    "service_unavailable",
    "failed",
]


# ========================================
# CART ERROR CODE
# ========================================

CartErrorCode = Literal[
    "AUTH_REQUIRED",
    "FORBIDDEN",
    "NOT_FOUND",
    "VALIDATION_ERROR",
    "SERVICE_TIMEOUT",
    "RESULT_UNKNOWN",
    "SERVICE_UNAVAILABLE",
    "SERVICE_ERROR",
    "SERVICE_NOT_CONFIGURED",
    "INVALID_RESPONSE",
    "ACTION_REJECTED",
]


# ========================================
# CART ITEM
# ========================================

class CartItemSummary(BaseModel):
    product_id: int = Field(gt=0)

    quantity: int = Field(ge=1)


# ========================================
# CART AGENT RESPONSE
# ========================================

class CartAgentResponse(BaseModel):

    operation: CartOperation

    status: CartStatus

    message: str

    product_id: int | None = Field(
        default=None,
        gt=0,
    )

    quantity: int | None = Field(
        default=None,
        ge=1,
    )

    items: list[CartItemSummary] = Field(
        default_factory=list,
    )

    error_code: CartErrorCode | None = None
