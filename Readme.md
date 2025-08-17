# Knowledge Graph CLI

A command-line tool to generate and manage interactive knowledge graphs from plain text using [Ollama](https://ollama.ai/) LLMs and [LangChain](https://www.langchain.com/).  
Graphs are rendered with [PyVis](https://pyvis.readthedocs.io/) for interactive visualization and can also be exported as JSON.

---

## Features

- Generate knowledge graphs from:
  - Inline text (`--text`)
  - `.txt` files (`--file`)
- Batch processing of all `.txt` files in a directory
- Interactive graph visualization in the browser
- JSON export of extracted nodes and relationships
- Caching of generated graphs to avoid redundant work
- Model discovery from locally available Ollama models
- Rich CLI output with progress indicators

---

## Installation

### Requirements
- Python 3.9+
- [Ollama](https://ollama.ai/) installed and accessible from `PATH`
- At least one Ollama model pulled (e.g. `ollama pull gemma:2b`)

### Setup
Clone the repository and install dependencies:

```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

(Optional) create a .env file to configure the output directory:

```bash
PATH_TO_GRAPH_DIR=output
```

### Usage

The CLI entry point is cli.py. Run with --help for options.
```bash
python cli.py --help
```

### Generate a graph from text
```bash
python cli.py generate --text "Alice met Bob in London."
```

### Generate a graph from a file
```bash
python cli.py generate --file input/test1.txt
```

### Batch process a directory
```bash
python cli.py batch ./input
```

### List saved graphs
```bash
python cli.py list
```

### View a saved graph
```bash
python cli.py view <graph-filename>
```

## Output
- Graphs are saved as .html files in the configured output directory (output/ by default).
- JSON exports include structured node and relationship data.

## Development Notes
- Graph generation is powered by langchain_experimental.graph_transformers.LLMGraphTransformer.
- Visualization is handled by pyvis.network.Network.
- Logs and progress indicators are managed with logging and rich.

## Example
```bash
python cli.py generate --file input/test1.txt --open
```

- Generates a graph for the provided text file
- Saves the graph as an .html file under output/
- Opens the graph in the default browser

## License
- MIT License. See LICENSE for details.