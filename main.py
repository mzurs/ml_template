"""Convenience entry point.

The actual command-line implementation lives in `src/ml_template/cli.py`.
Keeping this file tiny makes it easy to start the project from VS Code or a terminal
without duplicating application logic.
"""

from ml_template.cli import main


if __name__ == "__main__":
    main()
