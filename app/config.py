import os
from pathlib import Path


def load_environment_file() -> None:
    environment_file = Path(".env")

    if not environment_file.exists():
        return

    for line in environment_file.read_text(
        encoding="utf-8"
    ).splitlines():
        stripped_line = line.strip()

        if (
            not stripped_line
            or stripped_line.startswith("#")
            or "=" not in stripped_line
        ):
            continue

        key, value = stripped_line.split("=", maxsplit=1)

        os.environ.setdefault(
            key.strip(),
            value.strip(),
        )


load_environment_file()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./churn_monitoring.db",
)
