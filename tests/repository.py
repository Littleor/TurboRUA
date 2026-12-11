from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # the repository the tests are of


class Repository:
    """The repository's files and packages, as a test that reads every one of a kind finds them."""

    @staticmethod
    def files(pattern: str) -> list[Path]:
        """Returns the files of the repository that match ``pattern``, sorted."""
        return sorted(path for path in REPO.glob(pattern) if path.is_file())

    @staticmethod
    def packages(root: Path) -> list[Path]:
        """Returns the packages directly under ``root``, sorted."""
        return sorted(path for path in root.iterdir() if (path / "__init__.py").exists())
