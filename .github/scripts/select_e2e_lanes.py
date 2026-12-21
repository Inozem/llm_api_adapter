"""Select post-publish E2E lanes from a newline-delimited changed-path list."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable


_CORE_CANDIDATE_PATHS = (
    "pyproject.toml",
    "src/llm_api_adapter/",
)
_SHARED_CORE_PATHS = (
    "pyproject.toml",
    "src/llm_api_adapter/organization_registry.py",
    "src/llm_api_adapter/service_provider_registry.py",
    "src/llm_api_adapter/universal_adapter.py",
    "src/llm_api_adapter/adapters/base_adapter.py",
    "src/llm_api_adapter/adapters/structured_output.py",
    "src/llm_api_adapter/errors/",
    "src/llm_api_adapter/llm_registry/llm_registry.py",
    "src/llm_api_adapter/llm_registry/reasoning.py",
    "src/llm_api_adapter/llm_registry/request_rules.py",
    "src/llm_api_adapter/llms/async_streaming.py",
    "src/llm_api_adapter/llms/httpx_transport.py",
    "src/llm_api_adapter/llms/request_rules.py",
    "src/llm_api_adapter/llms/requests_transport.py",
    "src/llm_api_adapter/llms/streaming.py",
    "src/llm_api_adapter/llms/transports.py",
    "src/llm_api_adapter/models/",
)
_CORE_ONLY_SHARED_PATHS = (
    "README.md",
    "src/llm_api_adapter/__init__.py",
    "src/llm_api_adapter/adapters/__init__.py",
    "src/llm_api_adapter/llm_registry/__init__.py",
    "src/llm_api_adapter/llm_registry/llm_registry.json",
    "src/llm_api_adapter/llms/__init__.py",
)
_E2E_HARNESS_PATHS = (
    "tests/capability_scenarios.py",
    "tests/capability_selection.py",
    "tests/e2e/",
    "tests/fixtures/",
    "tests/requirements-test.txt",
    "pytest.ini",
    ".github/workflows/ci-dev-release.yml",
    ".github/scripts/",
)
_ORGANIZATION_E2E_PATHS = {
    "infomaniak": (
        "packages/organizations/infomaniak/tests/test_attachments.py",
    ),
    "kimi": ("packages/organizations/kimi/tests/e2e/",),
    "qwen": ("packages/organizations/qwen/tests/e2e/",),
    "deepseek": ("packages/organizations/deepseek/tests/e2e/",),
    "zai": ("packages/organizations/zai/tests/e2e/",),
}
_CORE_ORGANIZATION_PATHS = {
    "openai": (
        "src/llm_api_adapter/adapters/openai/",
        "src/llm_api_adapter/adapters/openai_adapter.py",
        "src/llm_api_adapter/adapters/openai_payloads.py",
        "src/llm_api_adapter/adapters/openai_streaming.py",
        "src/llm_api_adapter/llms/openai/",
        "src/llm_api_adapter/llm_registry/organizations/openai.json",
    ),
    "anthropic": (
        "src/llm_api_adapter/adapters/anthropic/",
        "src/llm_api_adapter/adapters/anthropic_adapter.py",
        "src/llm_api_adapter/adapters/anthropic_payloads.py",
        "src/llm_api_adapter/adapters/anthropic_streaming.py",
        "src/llm_api_adapter/llms/anthropic/",
        "src/llm_api_adapter/llm_registry/organizations/anthropic.json",
    ),
    "google": (
        "src/llm_api_adapter/adapters/google/",
        "src/llm_api_adapter/adapters/google_adapter.py",
        "src/llm_api_adapter/adapters/google_payloads.py",
        "src/llm_api_adapter/adapters/google_streaming.py",
        "src/llm_api_adapter/llms/google/",
        "src/llm_api_adapter/llm_registry/organizations/google.json",
    ),
}
_CORE_ORGANIZATIONS = ("openai", "anthropic", "google")


def _matches(paths: tuple[str, ...], prefixes: tuple[str, ...]) -> bool:
    return any(path.startswith(prefix) for path in paths for prefix in prefixes)


def _organization_package_changed(paths: tuple[str, ...], organization: str) -> bool:
    root = f"packages/organizations/{organization}/"
    package_files = ("MANIFEST.in", "README.md", "pyproject.toml")
    return any(
        path.startswith(f"{root}src/")
        or path in {f"{root}{name}" for name in package_files}
        for path in paths
    )


@dataclass(frozen=True)
class E2ELaneSelection:
    """Release-candidate distributions and E2E lanes selected by changed paths."""

    core: bool
    shared_core: bool
    core_organizations: tuple[str, ...]
    kimi: bool
    mistral: bool
    infomaniak: bool
    xai: bool
    qwen: bool
    deepseek: bool
    zai: bool
    kimi_e2e: bool
    mistral_e2e: bool
    infomaniak_e2e: bool
    xai_e2e: bool
    qwen_e2e: bool
    deepseek_e2e: bool
    zai_e2e: bool

    def github_outputs(self) -> dict[str, str]:
        return {
            "core": str(self.core).lower(),
            "shared_core": str(self.shared_core).lower(),
            "core_openai_e2e": str("openai" in self.core_organizations).lower(),
            "core_anthropic_e2e": str(
                "anthropic" in self.core_organizations
            ).lower(),
            "core_google_e2e": str("google" in self.core_organizations).lower(),
            "kimi": str(self.kimi).lower(),
            "kimi_e2e": str(self.kimi_e2e).lower(),
            "mistral": str(self.mistral).lower(),
            "infomaniak": str(self.infomaniak).lower(),
            "mistral_e2e": str(self.mistral_e2e).lower(),
            "infomaniak_e2e": str(self.infomaniak_e2e).lower(),
            "xai": str(self.xai).lower(),
            "xai_e2e": str(self.xai_e2e).lower(),
            "qwen": str(self.qwen).lower(),
            "qwen_e2e": str(self.qwen_e2e).lower(),
            "deepseek": str(self.deepseek).lower(),
            "deepseek_e2e": str(self.deepseek_e2e).lower(),
            "zai": str(self.zai).lower(),
            "zai_e2e": str(self.zai_e2e).lower(),
        }


def select_e2e_lanes(changed_paths: Iterable[str]) -> E2ELaneSelection:
    """Select only the release-candidate lanes affected by ``changed_paths``."""
    paths = tuple(path.strip() for path in changed_paths if path.strip())
    core = _matches(paths, _CORE_CANDIDATE_PATHS)
    e2e_harness = _matches(paths, _E2E_HARNESS_PATHS)
    shared_core = False
    core_organizations: tuple[str, ...] = ()

    if core:
        if _matches(paths, _SHARED_CORE_PATHS):
            shared_core = True
            core_organizations = _CORE_ORGANIZATIONS
        elif _matches(paths, _CORE_ONLY_SHARED_PATHS + _E2E_HARNESS_PATHS):
            core_organizations = _CORE_ORGANIZATIONS
        else:
            core_organizations = tuple(
                organization
                for organization in _CORE_ORGANIZATIONS
                if _matches(paths, _CORE_ORGANIZATION_PATHS[organization])
            )
            if not core_organizations:
                shared_core = True
                core_organizations = _CORE_ORGANIZATIONS
    elif e2e_harness:
        core_organizations = _CORE_ORGANIZATIONS

    kimi = _organization_package_changed(paths, "kimi")
    mistral = _organization_package_changed(paths, "mistral")
    infomaniak = _organization_package_changed(paths, "infomaniak")
    xai = _organization_package_changed(paths, "xai")
    qwen = _organization_package_changed(paths, "qwen")
    deepseek = _organization_package_changed(paths, "deepseek")
    zai = _organization_package_changed(paths, "zai")
    return E2ELaneSelection(
        core=core,
        shared_core=shared_core,
        core_organizations=core_organizations,
        kimi=kimi,
        mistral=mistral,
        infomaniak=infomaniak,
        xai=xai,
        qwen=qwen,
        deepseek=deepseek,
        zai=zai,
        kimi_e2e=(
            shared_core
            or kimi
            or e2e_harness
            or _matches(paths, _ORGANIZATION_E2E_PATHS["kimi"])
        ),
        mistral_e2e=shared_core or mistral or e2e_harness,
        infomaniak_e2e=(
            shared_core
            or infomaniak
            or e2e_harness
            or _matches(paths, _ORGANIZATION_E2E_PATHS["infomaniak"])
        ),
        xai_e2e=shared_core or xai or e2e_harness,
        qwen_e2e=(
            shared_core
            or qwen
            or e2e_harness
            or _matches(paths, _ORGANIZATION_E2E_PATHS["qwen"])
        ),
        deepseek_e2e=(
            shared_core
            or deepseek
            or e2e_harness
            or _matches(paths, _ORGANIZATION_E2E_PATHS["deepseek"])
        ),
        zai_e2e=(
            shared_core
            or zai
            or e2e_harness
            or _matches(paths, _ORGANIZATION_E2E_PATHS["zai"])
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-output", type=Path, required=True)
    args = parser.parse_args()

    outputs = select_e2e_lanes(sys.stdin.read().splitlines()).github_outputs()
    with args.github_output.open("a", encoding="utf-8") as output_file:
        for name, value in outputs.items():
            output_file.write(f"{name}={value}\n")


if __name__ == "__main__":
    main()
