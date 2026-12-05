"""Prompt templates for document extraction."""

from prompts.base_prompt import BasePromptTemplate, FewShotExample
from prompts.invoice_prompt import INVOICE_PROMPT_TEMPLATE
from prompts.resume_prompt import RESUME_PROMPT_TEMPLATE

__all__ = [
    "BasePromptTemplate",
    "FewShotExample",
    "INVOICE_PROMPT_TEMPLATE",
    "RESUME_PROMPT_TEMPLATE",
]
