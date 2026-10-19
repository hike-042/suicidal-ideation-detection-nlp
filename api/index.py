"""
Vercel serverless entry point.

Vercel's Python runtime looks for an ASGI `app` object in this file.
We simply import the FastAPI application from the existing app package.
"""

import sys
import os

# Ensure the project root is on the path so all imports resolve correctly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app  # noqa: F401  (Vercel picks this up as the ASGI handler)
