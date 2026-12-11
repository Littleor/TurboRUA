import re

from repository import REPO, Repository

TURBORUA = REPO / "turborua"
FAMILY_ROOTS = (TURBORUA / "envs", TURBORUA / "models")  # the packages of the env families and of the model families
SOURCE_SUFFIXES = (".py", ".yaml", ".md")


def test_the_generic_runtime_names_no_env_family_and_no_model_family():
    families = [family for root in FAMILY_ROOTS for family in Repository.packages(root)]
    # a family by the letters its package's name begins with: libero for libero_plus too, qwen for qwen3_5
    names = {re.match("[a-z]+", family.name).group() for family in families}
    # everything of turborua/ outside the families' packages
    generic_files = [
        path
        for path in Repository.files("turborua/**/*")
        if path.suffix in SOURCE_SUFFIXES and not any(parent in families for parent in path.parents)
    ]

    naming_lines = [
        f"{path.relative_to(REPO)}:{number}: {line.strip()}"
        for path in generic_files
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if any(name in line.lower() for name in names)
    ]

    assert names and generic_files
    assert not naming_lines
