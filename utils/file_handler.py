import os
import hashlib
from pathlib import Path
from utils.output_config import get_data_dir

def hash_text(text: str) -> str:
    """Generate SHA256 hash of input text."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def file_already_exist(hash_of_text: str) -> bool:
    """Check if a graph file with given hash exists."""
    data_dir = get_data_dir()
    return (data_dir / f"{hash_of_text}.html").exists()

def list_graph_files() -> list:
    """List all saved .html graph files."""
    data_dir = get_data_dir()
    try:
        return [f.name for f in data_dir.iterdir() if f.is_file() and f.suffix == ".html"]
    except PermissionError:
        print(f"Permission denied: Cannot read {data_dir}")
        return []

def save_graph_html(net, filename: str) -> str:
    """Save PyVis network to file and return path."""
    data_dir = get_data_dir()
    path = data_dir / filename
    try:
        net.save_graph(str(path))
        return str(path)
    except Exception as e:
        raise RuntimeError(f"Failed to save graph: {e}")