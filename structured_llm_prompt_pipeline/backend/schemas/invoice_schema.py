"""Strict Pydantic schemas for invoice document extraction."""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PaymentStatus = Literal[
    "paid",
    "unpaid",
    "pending",
    "partially_paid",
    "overdue",
    "cancelled",
]


class SellerInfo(BaseModel):
    """Seller or vendor details extracted from an invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Seller or issuing company name.",
    )
    address: Optional[str] = Field(
        default=None,
        description="Seller physical or mailing address.",
    )


class CustomerInfo(BaseModel):
    """Customer and billing details extracted from an invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Customer or recipient name.",
    )
    billing_address: Optional[str] = Field(
        default=None,
        description="Customer billing address.",
    )


class InvoiceItem(BaseModel):
    """Individual line item in an invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: str = Field(
        ...,
        min_length=1,
        description="Description of the billed product or service.",
    )
    quantity: float = Field(
        ...,
        gt=0,
        description="Quantity billed (must be greater than 0).",
    )
    unit_price: float = Field(
        ...,
        ge=0,
        description="Unit price for one unit of the item.",
    )
    total: float = Field(
        ...,
        ge=0,
        description="Line item total amount.",
    )


class InvoiceAnalysis(BaseModel):
    """Validated structured representation of an analyzed invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_type: Literal["invoice"] = Field(
        default="invoice",
        description="Fixed document type identifier.",
    )
    invoice_number: Optional[str] = Field(
        ...,
        min_length=1,
        description="Unique invoice number or reference ID.",
    )
    invoice_date: Optional[date] = Field(
        ...,
        description="Invoice issue date in ISO YYYY-MM-DD format.",
    )
    due_date: Optional[date] = Field(
        ...,
        description="Payment due date in ISO YYYY-MM-DD format.",
    )
    seller: SellerInfo = Field(
        ...,
        description="Seller or issuing company information.",
    )
    customer: CustomerInfo = Field(
        ...,
        description="Customer name and billing address.",
    )
    items: list[InvoiceItem] = Field(
        ...,
        description="List of billed line items.",
    )
    subtotal: Optional[float] = Field(
        ...,
        ge=0,
        description="Subtotal before tax and discount.",
    )
    tax: Optional[float] = Field(
        ...,
        ge=0,
        description="Total tax amount applied.",
    )
    discount: Optional[float] = Field(
        default=None,
        ge=0,
        description="Discount amount applied, if any.",
    )
    total_amount: Optional[float] = Field(
        ...,
        ge=0,
        description="Final total invoice amount due.",
    )
    currency: Optional[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
        description="Three-letter ISO 4217 currency code (e.g. USD, EUR, BDT).",
    )
    payment_status: Optional[PaymentStatus] = Field(
        default=None,
        description="Payment status when specified in the invoice.",
    )

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: object) -> object:
        """Normalize lowercase ISO currency strings to uppercase."""
        if isinstance(value, str):
            cleaned = value.strip().upper()
            return cleaned or None
        return value

    @field_validator("payment_status", mode="before")
    @classmethod
    def normalize_payment_status(cls, value: object) -> object:
        """Normalize payment status text into canonical lowercase tokens."""
        if isinstance(value, str):
            cleaned = value.strip().lower().replace(" ", "_").replace("-", "_")
            if not cleaned:
                return None
            aliases = {
                "paid_in_full": "paid",
                "settled": "paid",
                "due": "unpaid",
                "open": "unpaid",
                "partial": "partially_paid",
                "partially_settled": "partially_paid",
                "past_due": "overdue",
                "void": "cancelled",
                "canceled": "cancelled",
            }
            return aliases.get(cleaned, cleaned)
        return value

    @model_validator(mode="after")
    def validate_dates_order(self) -> InvoiceAnalysis:
        """Ensure due_date is not earlier than invoice_date when both exist."""
        if self.invoice_date and self.due_date and self.due_date < self.invoice_date:
            raise ValueError(
                f"due_date ({self.due_date}) cannot be earlier than "
                f"invoice_date ({self.invoice_date})."
            )
        return self
