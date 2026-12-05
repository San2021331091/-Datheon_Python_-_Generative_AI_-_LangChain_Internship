"""Parameterized prompt template and few-shot examples for invoice analysis."""

from __future__ import annotations

from prompts.base_prompt import BasePromptTemplate, FewShotExample
from schemas.invoice_schema import InvoiceAnalysis

INVOICE_FEW_SHOT_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        name="complete_invoice",
        document_text=(
            "INVOICE #INV-2026-001\n"
            "Issue Date: December 1, 2026\n"
            "Due Date: December 15, 2026\n"
            "Status: Unpaid\n\n"
            "From:\n"
            "ABC Technologies\n"
            "Dhaka, Bangladesh\n\n"
            "Bill To:\n"
            "John Smith\n"
            "45 Oak Avenue, Austin, TX 78701\n\n"
            "Line Items:\n"
            "1. Software Development | Qty: 2 | Unit Price: $500.00 | Line Total: $1000.00\n\n"
            "Subtotal: $1000.00\n"
            "Tax: $50.00\n"
            "Discount: $0.00\n"
            "Total Amount Due: $1050.00 USD"
        ),
        expected_output={
            "document_type": "invoice",
            "invoice_number": "INV-2026-001",
            "invoice_date": "2026-12-01",
            "due_date": "2026-12-15",
            "seller": {
                "name": "ABC Technologies",
                "address": "Dhaka, Bangladesh",
            },
            "customer": {
                "name": "John Smith",
                "billing_address": "45 Oak Avenue, Austin, TX 78701",
            },
            "items": [
                {
                    "description": "Software Development",
                    "quantity": 2.0,
                    "unit_price": 500.0,
                    "total": 1000.0,
                }
            ],
            "subtotal": 1000.0,
            "tax": 50.0,
            "discount": 0.0,
            "total_amount": 1050.0,
            "currency": "USD",
            "payment_status": "unpaid",
        },
    ),
    FewShotExample(
        name="partial_invoice_missing_fields",
        document_text=(
            "Northwind Consulting Ltd.\n"
            "Invoice No: NW-884\n"
            "Date: 2026-10-04\n"
            "Customer: Acme Retail Corp\n"
            "Services: Cloud Migration Audit (1 unit @ EUR 1,200.00) = EUR 1,200.00\n"
            "Total Due: EUR 1,200.00"
        ),
        expected_output={
            "document_type": "invoice",
            "invoice_number": "NW-884",
            "invoice_date": "2026-10-04",
            "due_date": None,
            "seller": {
                "name": "Northwind Consulting Ltd.",
                "address": None,
            },
            "customer": {
                "name": "Acme Retail Corp",
                "billing_address": None,
            },
            "items": [
                {
                    "description": "Cloud Migration Audit",
                    "quantity": 1.0,
                    "unit_price": 1200.0,
                    "total": 1200.0,
                }
            ],
            "subtotal": None,
            "tax": None,
            "discount": None,
            "total_amount": 1200.0,
            "currency": "EUR",
            "payment_status": None,
        },
    ),
)

INVOICE_PROMPT_TEMPLATE = BasePromptTemplate(
    document_type="invoice",
    system_role=(
        "You are a precision financial document extraction engine specialized in "
        "analyzing commercial invoices, billing statements, and receipts."
    ),
    schema_model=InvoiceAnalysis,
    extraction_rules=(
        "Convert all dates (invoice_date, due_date) into strict ISO 8601 format YYYY-MM-DD.",
        "Normalize currency symbols or names into 3-letter uppercase ISO 4217 codes (e.g. $ -> USD, € -> EUR, £ -> GBP, ৳ -> BDT).",
        "Extract numeric monetary values and quantities as plain numbers without currency symbols or thousands separators.",
        "Map payment_status strictly to one of: 'paid', 'unpaid', 'pending', 'partially_paid', 'overdue', 'cancelled', or null if omitted.",
        "Extract every billed line item into items with description, positive quantity, unit_price, and line total.",
        "Distinguish clearly between seller (issuer/vendor) and customer (billed recipient).",
        "Set any missing scalar field (such as discount, due_date, billing_address, or payment_status) to null.",
    ),
    few_shot_examples=INVOICE_FEW_SHOT_EXAMPLES,
)
