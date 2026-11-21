"""Keep independently provisioned skill libraries separate on one robot deployment."""
import os
import re


def library_dir(data):
    name = os.environ.get("HOUSE_SKILL_NAMESPACE", "")
    if not name:
        return data / "skill-library"
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name):
        raise ValueError("invalid skill-library namespace")
    return data / "skill-library" / "namespaces" / name
