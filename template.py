"""PROJECT SCAFFOLD GENERATOR. Creates the entire folder/file structure from scratch.

Usage:
    python template.py -o my-project
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STRUCTURE = {
    "dirs": [
        "config",
        "src/movie_recommender",
        "data",
        "tests",
        "notebooks",
        "models",
        "plots",
        "logs",
    ],
    "copy_files": {
        "config/config.yaml": "config/config.yaml",
        "src/movie_recommender/__init__.py": "src/movie_recommender/__init__.py",
        "src/movie_recommender/config.py": "src/movie_recommender/config.py",
        "src/movie_recommender/data.py": "src/movie_recommender/data.py",
        "src/movie_recommender/train.py": "src/movie_recommender/train.py",
        "src/movie_recommender/predict.py": "src/movie_recommender/predict.py",
        "src/movie_recommender/utils.py": "src/movie_recommender/utils.py",
        "main.py": "main.py",
        "template.py": "template.py",
        "tests/__init__.py": "tests/__init__.py",
        "tests/test_data.py": "tests/test_data.py",
        "tests/test_train.py": "tests/test_train.py",
        "pyproject.toml": "pyproject.toml",
        "Dockerfile": "Dockerfile",
        "heroku.yaml": "heroku.yaml",
        ".gitignore": ".gitignore",
        ".env.example": ".env.example",
        "sample_listing.json": "sample_listing.json",
        "README.md": "README.md",
    },
    "empty_dirs_with_gitkeep": [
        "data",
        "models",
        "plots",
        "logs",
    ],
}


def generate(output_dir: str) -> None:
    """Create the project scaffold at *output_dir*."""
    out = Path(output_dir).resolve()
    if out.exists():
        print(f"Directory already exists: {out}")
        sys.exit(1)

    out.mkdir(parents=True)

    for d in STRUCTURE["dirs"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    for rel_src, rel_dst in STRUCTURE["copy_files"].items():
        src = ROOT / rel_src
        dst = out / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copy2(src, dst)
        else:
            dst.touch()

    for d in STRUCTURE["empty_dirs_with_gitkeep"]:
        gitkeep = out / d / ".gitkeep"
        gitkeep.touch()

    _write_gitignore(out / ".gitignore")
    _write_env_example(out / ".env.example")
    _write_sample_listing(out / "sample_listing.json")

    print(f"Project scaffold created at: {out}")


def _write_gitignore(path: Path) -> None:
    content = """\
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
env/
*.joblib
*.pkl
models/
plots/
logs/
data/*.csv
data/*.txt
.ipynb_checkpoints/
.env
.pytest_cache/
.mypy_cache/
dist/
build/
"""
    path.write_text(content)


def _write_env_example(path: Path) -> None:
    content = """\
# TMDB API key (optional, for live movie data)
TMDB_API_KEY=your_api_key_here
"""
    path.write_text(content)


def _write_sample_listing(path: Path) -> None:
    content = """\
{
  "review_text": "This movie was absolutely fantastic! Great acting and storyline.",
  "movie_title": "avatar"
}
"""
    path.write_text(content)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate project scaffold")
    parser.add_argument("-o", "--output", required=True, help="Output directory name")
    cli_args = parser.parse_args()
    generate(cli_args.output)
