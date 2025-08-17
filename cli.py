import typer
from pathlib import Path
import webbrowser
import json
import logging
from typing import List
import asyncio

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_experimental.graph_transformers import LLMGraphTransformer

# Local modules
from graph.graph_generator import generate_knowledge_graph
from utils.file_handler import hash_text, file_already_exist, save_graph_html
from llm.model_handler import get_ollama_models
from utils.output_config import get_data_dir

# Initialize console for rich output
console = Console()

app = typer.Typer(
    name="Knowledge Graph CLI",
    help="Generate and manage interactive knowledge graphs from text using Ollama.",
    add_completion=False,
)

# ASCII Art for "p.tiwari"
ASCII_ART = r"""
╔╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╤╗
╟┼┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┴┼╢
╟┤                            __                   __   ├╢
╟┤                           [  |                 |  ]  ├╢
╟┤ _ .--..--.   ,--.   .--.   | |--.  .---.   .--.| |   ├╢
╟┤[ `.-. .-. | `'_\ : ( (`\]  | .-. |/ /__\\/ /'`\' |   ├╢
╟┤ | | | | | | // | |, `'.'.  | | | || \__.,| \__/  |   ├╢
╟┤[___||__||__]\'-;__/[\__) )[___]|__]'.__.' '.__.;__]  ├╢
╟┤                 / |_       / |_                      ├╢
╟┤ _ .--.    .--. `| |-',--. `| |-' .--.   .---.  .--.  ├╢
╟┤[ '/'`\ \/ .'`\ \| | `'_\ : | | / .'`\ \/ /__\\( (`\] ├╢
╟┤ | \__/ || \__. || |,// | |,| |,| \__. || \__., `'.'. ├╢
╟┤ | ;.__/  '.__.' \__/\'-;__/\__/ '.__.'  '.__.'[\__) )├╢
╟┤[__|                                                  ├╢
╟┼┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┬┼╢
╚╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╧╝
                                                                 
          A CLI tool for building knowledge graphs from text.
"""

@app.callback(invoke_without_command=True)
def main(ctx: typer.Context):
    """
    Display ASCII art and usage help when no command is given.
    Shows help for --help, and custom splash for no args.
    """
    if ctx.invoked_subcommand is None:
        # Only show splash screen if no subcommand AND not asking for help
        if "--help" in ctx.args or "-h" in ctx.args:
            return  # Let Typer handle --help normally
        console.print(ASCII_ART, style="cyan")
        console.print(ctx.get_help(), style="white")
        console.print("\n Run with --help to see available commands.", style="bright_blue")


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def export_graph_to_json(text: str, model: str, text_hash: str):
    """
    Extract graph data and save to JSON using the same LLM pipeline.
    """
    try:
        llm = ChatOllama(temperature=0, model=model, timeout=60)
        graph_transformer = LLMGraphTransformer(llm=llm)
        documents = [Document(page_content=text)]
        graph_docs = asyncio.run(graph_transformer.aconvert_to_graph_documents(documents))

        if not graph_docs:
            logging.warning("No graph data to export.")
            return

        doc = graph_docs[0]
        data = {
            "nodes": [
                {
                    "id": node.id,
                    "type": node.type or "Unknown",
                    "properties": dict(node.attributes)
                }
                for node in doc.nodes
            ],
            "relationships": [
                {
                    "source": rel.source.id,
                    "target": rel.target.id,
                    "type": rel.type or "RELATED",
                    "properties": dict(rel.attributes)
                }
                for rel in doc.relationships
            ]
        }

        json_path = get_data_dir() / f"{text_hash}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logging.info(f"Graph data exported to {json_path}")

    except Exception as e:
        logging.error(f"Failed to export JSON: {e}")


@app.command()
def generate(
    text: str = typer.Option(None, "--text", "-t", help="Text input directly."),
    file: Path = typer.Option(None, "--file", "-f", help="Path to a .txt file."),
    model: str = typer.Option(None, "--model", "-m", help="Ollama model to use."),
    open_graph: bool = typer.Option(False, "--open", help="Open the graph in browser after generation."),
    export_json: bool = typer.Option(None, "--export-json", help="Export graph data to JSON. Prompts if not set."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable detailed logging."),
):
    """
    Generate a knowledge graph from text or a file.
    """
    setup_logging(verbose)
    logger = logging.getLogger("generate")

    # Ensure data directory is accessible
    try:
        data_dir = get_data_dir()
    except Exception as e:
        logger.error(f"Failed to access data directory: {e}")
        raise typer.Exit(code=1)

    # Check for models
    available_models = get_ollama_models()
    if not available_models:
        logger.error("No Ollama models found. Please run: ollama pull gemma:2b")
        raise typer.Exit(code=1)

    # Input validation
    if not text and not file:
        logger.error("You must provide either --text or --file.")
        raise typer.Exit(code=1)

    if file:
        if not file.exists():
            logger.error(f"File {file} does not exist.")
            raise typer.Exit(code=1)
        if file.suffix.lower() != ".txt":
            logger.warning("Expected a .txt file.")
        try:
            text = file.read_text(encoding="utf-8")
            logger.info(f"Loaded {len(text)} characters from {file}")
        except Exception as e:
            logger.error(f"Error reading file: {e}")
            raise typer.Exit(code=1)

    if not text.strip():
        logger.error("Input text is empty.")
        raise typer.Exit(code=1)

    # Select model
    if model:
        if model not in available_models:
            logger.error(f"Model '{model}' not found. Available: {available_models}")
            raise typer.Exit(code=1)
        selected_model = model
    else:
        # Interactive selection
        console.print(f"[bold]Available Ollama models:[/]")
        for idx, m in enumerate(available_models, start=1):
            console.print(f"  [bright_cyan]{idx}. {m}[/]")
        
        default_choice = 1
        choice = typer.prompt(
            f"Select model (1-{len(available_models)})",
            type=int,
            default=default_choice,
            show_default=True
        )
        if 1 <= choice <= len(available_models):
            selected_model = available_models[choice - 1]
        else:
            selected_model = available_models[0]
            logger.warning(f"Invalid choice. Falling back to: {selected_model}")

    logger.info(f"Using model: {selected_model}")

    # Hash and cache check
    text_hash = hash_text(text)
    filename = f"{text_hash}.html"
    filepath = data_dir / filename

    if file_already_exist(text_hash):
        logger.info(f"Found cached graph: {filename}")
    else:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
            progress.add_task("Generating knowledge graph...", total=None)
            try:
                net = generate_knowledge_graph(text, selected_model)
                save_graph_html(net, filename)
                logger.info(f"Graph saved to {filepath}")
            except Exception as e:
                logger.error(f"Graph generation failed: {e}")
                raise typer.Exit(code=1)

        # Export to JSON?
        if export_json or (export_json is None and typer.confirm("Do you want to export the graph data to JSON?", default=True)):
            export_graph_to_json(text, selected_model, text_hash)

    # Open in browser
    if open_graph:
        abs_path = filepath.resolve()
        webbrowser.open(f"file://{abs_path}")
        logger.info(f"Opened graph in browser: {abs_path}")


@app.command()
def batch(
    directory: Path = typer.Argument(..., help="Directory containing .txt files."),
    model: str = typer.Option(None, "--model", "-m", help="Ollama model to use."),
    open_each: bool = typer.Option(False, "--open", help="Open each graph in browser after generation."),
    export_json: bool = typer.Option(False, "--export-json", help="Export each graph to JSON without prompting."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """
    Process all .txt files in a directory to generate knowledge graphs.
    """
    setup_logging(verbose)
    logger = logging.getLogger("batch")

    # Ensure data directory is accessible
    try:
        data_dir = get_data_dir()
    except Exception as e:
        logger.error(f"Failed to access data directory: {e}")
        raise typer.Exit(code=1)

    if not directory.exists() or not directory.is_dir():
        logger.error(f"Directory {directory} does not exist or is not a folder.")
        raise typer.Exit(code=1)

    txt_files: List[Path] = [f for f in directory.iterdir() if f.is_file() and f.suffix.lower() == ".txt"]
    if not txt_files:
        logger.info("No .txt files found in the directory.")
        return

    # Get available models
    available_models = get_ollama_models()
    if not available_models:
        logger.error("No Ollama models found. Please pull a model first, e.g., `ollama pull gemma:2b`")
        raise typer.Exit(code=1)

    # Select model interactively if not provided
    if model:
        if model not in available_models:
            logger.error(f"Model '{model}' not available. Installed models: {available_models}")
            raise typer.Exit(code=1)
        selected_model = model
    else:
        console.print("[bold cyan]Available Ollama models:[/]")
        for idx, m in enumerate(available_models, start=1):
            console.print(f"  [bright_yellow]{idx}.[/] {m}")
        default_choice = 1
        try:
            choice = typer.prompt(
                f"\nSelect model (1-{len(available_models)})", 
                type=int, 
                default=default_choice, 
                show_default=True
            )
            if 1 <= choice <= len(available_models):
                selected_model = available_models[choice - 1]
            else:
                selected_model = available_models[0]
                logger.warning(f"Invalid choice. Falling back to: {selected_model}")
        except (ValueError, RuntimeError):
            selected_model = available_models[0]
            logger.warning(f"Invalid input. Using default model: {selected_model}")

    logger.info(f"Processing {len(txt_files)} file(s) using model '{selected_model}'")

    # Process each file
    for txt_file in txt_files:
        logger.info(f"Processing: {txt_file.name}")
        try:
            text = txt_file.read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to read {txt_file}: {e}")
            continue

        if not text.strip():
            logger.warning(f"Skipped '{txt_file}': file is empty.")
            continue

        # Generate hash for caching
        text_hash = hash_text(text)
        html_filename = f"{text_hash}.html"
        html_path = data_dir / html_filename

        # Check cache
        if file_already_exist(text_hash):
            logger.info(f"  → Cached: {html_filename}")
        else:
            with Progress(
                SpinnerColumn(),
                TextColumn(f"[bright_green]{txt_file.name}[/] • Generating graph..."),
                transient=True
            ) as progress:
                progress.add_task("Processing", total=None)
                try:
                    net = generate_knowledge_graph(text, selected_model)
                    save_graph_html(net, html_filename)
                    logger.info(f"  → Saved: {html_filename}")
                except Exception as e:
                    logger.error(f" → Failed to generate graph: {e}")
                    continue

            # Export JSON if requested
            if export_json:
                try:
                    export_graph_to_json(text, selected_model, text_hash)
                except Exception as e:
                    logger.error(f"  → JSON export failed: {e}")

        # Open in browser if requested
        if open_each:
            try:
                webbrowser.open(f"file://{html_path.resolve()}")
                logger.info(f" → Opened in browser: {html_filename}")
            except Exception as e:
                logger.error(f" → Failed to open in browser: {e}")


@app.command()
def list():
    """
    List all saved graph files.
    """
    try:
        data_dir = get_data_dir()
        graph_files = [f.name for f in data_dir.iterdir() if f.is_file() and f.suffix == ".html"]
    except Exception as e:
        logging.error(f"Failed to read data directory: {e}")
        raise typer.Exit(code=1)

    if not graph_files:
        console.print("No saved graphs found.", style="yellow")
        return

    console.print("Saved Graphs:", style="bold bright_blue")
    for f in sorted(graph_files):
        console.print(f"  • {f}")


@app.command()
def view(filename: str = typer.Argument(..., help="Name of the saved graph file to view.")):
    """
    Open a saved graph in the default web browser.
    """
    try:
        data_dir = get_data_dir()
    except Exception as e:
        logging.error(f"Failed to access data directory: {e}")
        raise typer.Exit(code=1)

    if not filename.endswith(".html"):
        filename = f"{filename}.html"

    filepath = data_dir / filename
    if not filepath.exists():
        logging.error(f"Graph file '{filename}' not found.")
        raise typer.Exit(code=1)

    abs_path = filepath.resolve()
    console.print(f"Opening: {abs_path}", style="green")
    webbrowser.open(f"file://{abs_path}")

if __name__ == "__main__":
    app()