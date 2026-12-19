"""Unified Non-Aqueous Clean-Agent, Inert-Gas, Aerosol & Water-Mist FDS Toolkit (Prototype 5)."""

from .clean_agent_designer import (
    AGENT_LIBRARY,
    AgentSpec,
    CleanAgentDesigner,
    DamperDesign,
    SuppressionMetrics,
    SuppressionPostProcessor,
)

__all__ = [
    "AGENT_LIBRARY",
    "AgentSpec",
    "CleanAgentDesigner",
    "DamperDesign",
    "SuppressionMetrics",
    "SuppressionPostProcessor",
]
