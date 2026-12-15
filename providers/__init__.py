"""Provider Pattern package for Local On-Premise & Microsoft Azure AI/ML services."""

from providers.base import BaseLLMProvider, BaseOCRProvider, get_provider_registry_status
from providers.llm_providers import (
    AzureOpenAILLMProvider,
    GeminiLLMProvider,
    LocalDeterministicLLMProvider,
    OpenAILLMProvider,
    generate_rag_answer_with_providers,
    resolve_llm_provider_chain,
)
from providers.ocr_providers import (
    AzureDocumentIntelligenceOCRProvider,
    LocalEasyOCRCUDAProvider,
    extract_ktp_lines_with_provider,
    resolve_ocr_provider,
)

__all__ = [
    "BaseLLMProvider",
    "BaseOCRProvider",
    "get_provider_registry_status",
    "AzureOpenAILLMProvider",
    "GeminiLLMProvider",
    "OpenAILLMProvider",
    "LocalDeterministicLLMProvider",
    "resolve_llm_provider_chain",
    "generate_rag_answer_with_providers",
    "AzureDocumentIntelligenceOCRProvider",
    "LocalEasyOCRCUDAProvider",
    "resolve_ocr_provider",
    "extract_ktp_lines_with_provider",
]
