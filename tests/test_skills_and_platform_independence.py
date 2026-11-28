"""Tests verifying active Skills match real Python modules and src/medtner/ is platform-independent."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import yaml

from medtner.config import ProjectPaths

FORBIDDEN_ENGINE_COUPLINGS: tuple[str, ...] = (
    ".agents",
    "antigravity",
    ".gemini",
    "SKILL.md",
    "hooks.json",
)


def _parse_frontmatter(md_text: str) -> dict:
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", md_text, flags=re.DOTALL)
    assert match is not None, "Missing YAML frontmatter block."
    data = yaml.safe_load(match.group(1))
    assert isinstance(data, dict)
    return data


def test_all_active_skills_have_implemented_and_runnable_python_modules() -> None:
    paths = ProjectPaths.from_root()
    skills_root = paths.root / ".agents/skills"
    assert skills_root.is_dir()

    skill_dirs = sorted(p for p in skills_root.iterdir() if p.is_dir())
    assert len(skill_dirs) == 7, (
        f"Expected exactly 7 implemented skills (MB-001 + MB-002.1 + MB-003 + MB-035B), found {[p.name for p in skill_dirs]}"
    )

    module_pattern = re.compile(r"python\s+-m\s+([a-zA-Z0-9_.]+)")

    for skill_dir in skill_dirs:
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.is_file(), f"Missing SKILL.md in {skill_dir}"
        text = skill_md.read_text(encoding="utf-8")
        fm = _parse_frontmatter(text)
        assert fm.get("name") == skill_dir.name
        assert isinstance(fm.get("description"), str) and len(fm["description"].strip()) > 20
        assert "[PLANNED]" not in text.upper(), f"Unimplemented skill leaked into {skill_md}"

        referenced_modules = sorted(set(module_pattern.findall(text)))
        assert referenced_modules, f"Skill {skill_dir.name} must invoke at least one python -m module."

        for mod_name in referenced_modules:
            spec = importlib.util.find_spec(mod_name)
            assert spec is not None, f"Skill {skill_dir.name} references non-existent module {mod_name!r}"
            proc = subprocess.run(
                [sys.executable, "-m", mod_name, "--help"],
                cwd=str(paths.root),
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (
                f"Module {mod_name!r} --help failed (code {proc.returncode}): {proc.stderr}"
            )


def test_rules_have_valid_structure_and_size_budget() -> None:
    paths = ProjectPaths.from_root()
    agents_md = paths.root / "AGENTS.md"
    assert agents_md.is_file()
    agents_text = agents_md.read_text(encoding="utf-8")
    assert not agents_text.startswith("---"), "Standalone AGENTS.md must not contain YAML frontmatter."
    assert len(agents_text.encode("utf-8")) < 24_000

    rules_dir = paths.root / ".agents/rules"
    rule_files = sorted(rules_dir.glob("*.md"))
    assert len(rule_files) == 4
    for rf in rule_files:
        content = rf.read_text(encoding="utf-8")
        fm = _parse_frontmatter(content)
        assert fm.get("trigger") in ("always_on", "model_decision", "glob", "manual")
        assert isinstance(fm.get("description"), str) and fm["description"].strip()
        assert len(content.encode("utf-8")) < 24_000


def test_core_engine_is_completely_platform_independent() -> None:
    paths = ProjectPaths.from_root()
    src_root = paths.root / "src/medtner"
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        # Check AST imports and string literals for any orchestration coupling
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in FORBIDDEN_ENGINE_COUPLINGS:
                        assert forbidden not in alias.name.lower(), (
                            f"Forbidden coupling {alias.name!r} in {py_file}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in FORBIDDEN_ENGINE_COUPLINGS:
                    assert forbidden not in node.module.lower(), (
                        f"Forbidden import {node.module!r} in {py_file}"
                    )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                lowered = node.value.lower()
                for forbidden in FORBIDDEN_ENGINE_COUPLINGS:
                    assert forbidden.lower() not in lowered, (
                        f"Platform coupling literal {node.value!r} found in {py_file}"
                    )
