"""Hermes ContextEngine entry point; loading alone installs no transport hooks."""
from .engine import register

__all__ = ['register']
