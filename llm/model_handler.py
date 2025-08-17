# File: llm/model_handler.py

import subprocess
import logging
import os
from functools import lru_cache

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_ollama_models() -> list:
    """
    Get list of available Ollama models in 'name:tag' format.
    Returns empty list if Ollama is not available.
    """
    try:
        result = subprocess.run(
            ["ollama", "list"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            env=os.environ
        )
        if result.returncode != 0:
            logger.warning(f"Ollama list failed: {result.stderr.strip()}")
            return []

        lines = result.stdout.strip().splitlines()
        if len(lines) < 2:
            return []

        models = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 1:
                full_name = parts[0]  # This is already in format "name:tag"
                models.append(full_name)

        # Remove duplicates, keep order
        models = list(dict.fromkeys(models))
        logger.info(f"Found Ollama models: {models}")
        return sorted(models)  # Sort alphabetically

    except FileNotFoundError:
        logger.error("Ollama not found. Is it installed and in PATH?")
    except subprocess.TimeoutExpired:
        logger.error("Ollama command timed out.")
    except Exception as e:
        logger.error(f"Unexpected error listing models: {e}")

    return []