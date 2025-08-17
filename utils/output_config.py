import os
from dotenv import load_dotenv
from pathlib import Path

# Load env once, at startup
load_dotenv()

def get_data_dir() -> Path:
    """Safely get and create the data directory."""
    data_dir = Path(os.getenv("PATH_TO_GRAPH_DIR", "output"))
    try:
        data_dir.mkdir(exist_ok=True, parents=True)
        return data_dir.resolve()
    except Exception as e:
        raise RuntimeError(f"Failed to create/access data directory '{data_dir}': {e}")