import importlib.util
from pathlib import Path
import re
import subprocess
import sys

import pytest


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_SELECTOR_PATH = _REPOSITORY_ROOT / ".github" / "scripts" / "select_e2e_lanes.py"
_WORKFLOW_PATH = _REPOSITORY_ROOT / ".github" / "workflows" / "ci-dev-release.yml"
_PR_WORKFLOW_PATH = _REPOSITORY_ROOT / ".github" / "workflows" / "ci-dev.yml"
_EXTERNAL_ORGANIZATIONS = ("kimi", "mistral", "xai", "qwen", "deepseek", "zai")
_MODULE_SPEC = importlib.util.spec_from_file_location(
    "ci_e2e_lane_selector", _SELECTOR_PATH
)
assert _MODULE_SPEC is not None
assert _MODULE_SPEC.loader is not None
_SELECTOR = importlib.util.module_from_spec(_MODULE_SPEC)
sys.modules[_MODULE_SPEC.name] = _SELECTOR
_MODULE_SPEC.loader.exec_module(_SELECTOR)


def _workflow_job(workflow: str, name: str) -> str:
    match = re.search(
        rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:|\Z)",
        workflow,
    )
    assert match is not None, f"Missing workflow job: {name}"
    return match.group(1)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "changed_paths",
        "core",
        "shared_core",
        "organizations",
        "mistral_e2e",
        "xai_e2e",
        "qwen_e2e",
    ),
    [
        (
            ["src/llm_api_adapter/llm_registry/organizations/anthropic.json"],
            True,
            False,
            ("anthropic",),
            False,
            False,
            False,
        ),
        (
            ["src/llm_api_adapter/llms/google/async_client.py"],
            True,
            False,
            ("google",),
            False,
            False,
            False,
        ),
        (
            ["src/llm_api_adapter/adapters/structured_output.py"],
            True,
            True,
            ("openai", "anthropic", "google"),
            True,
            True,
            True,
        ),
        (
            ["src/llm_api_adapter/llm_registry/llm_registry.json"],
            True,
            False,
            ("openai", "anthropic", "google"),
            False,
            False,
            False,
        ),
        (
            ["src/llm_api_adapter/new_shared_module.py"],
            True,
            True,
            ("openai", "anthropic", "google"),
            True,
            True,
            True,
        ),
        (
            ["packages/organizations/mistral/src/llm_api_adapter_mistral/adapter.py"],
            False,
            False,
            (),
            True,
            False,
            False,
        ),
        (
            ["tests/e2e/test_tools_auto_loop.py"],
            False,
            False,
            ("openai", "anthropic", "google"),
            True,
            True,
            True,
        ),
        (
            ["packages/organizations/qwen/tests/e2e/test_live_contract.py"],
            False,
            False,
            (),
            False,
            False,
            True,
        ),
    ],
)
def test_select_e2e_lanes_classifies_shared_and_organization_paths(
    changed_paths,
    core,
    shared_core,
    organizations,
    mistral_e2e,
    xai_e2e,
    qwen_e2e,
):
    selection = _SELECTOR.select_e2e_lanes(changed_paths)

    assert selection.core is core
    assert selection.shared_core is shared_core
    assert selection.core_organizations == organizations
    assert selection.mistral_e2e is mistral_e2e
    assert selection.xai_e2e is xai_e2e
    assert selection.qwen_e2e is qwen_e2e
    outputs = selection.github_outputs()
    for organization in ("openai", "anthropic", "google"):
        assert outputs[f"core_{organization}_e2e"] == str(
            organization in organizations
        ).lower()


@pytest.mark.unit
def test_root_readme_change_does_not_select_a_release_candidate():
    selection = _SELECTOR.select_e2e_lanes(["README.md"])

    assert selection.core is False
    assert selection.shared_core is False
    assert selection.core_organizations == ()
    assert not any(
        (
            selection.kimi,
            selection.mistral,
            selection.xai,
            selection.qwen,
            selection.deepseek,
            selection.zai,
            selection.kimi_e2e,
            selection.mistral_e2e,
            selection.xai_e2e,
            selection.qwen_e2e,
            selection.deepseek_e2e,
            selection.zai_e2e,
        )
    )


@pytest.mark.unit
def test_core_manifest_change_still_selects_core_candidate():
    selection = _SELECTOR.select_e2e_lanes(["pyproject.toml"])

    assert selection.core is True
    assert selection.shared_core is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "changed_path",
    ("tests/capability_scenarios.py", "tests/capability_selection.py"),
)
def test_capability_routing_changes_select_every_e2e_lane(changed_path):
    selection = _SELECTOR.select_e2e_lanes([changed_path])

    assert selection.core is False
    assert selection.shared_core is False
    assert selection.core_organizations == ("openai", "anthropic", "google")
    assert not any(
        (
            selection.kimi,
            selection.mistral,
            selection.xai,
            selection.qwen,
            selection.deepseek,
            selection.zai,
        )
    )
    assert all(
        (
            selection.kimi_e2e,
            selection.mistral_e2e,
            selection.xai_e2e,
            selection.qwen_e2e,
            selection.deepseek_e2e,
            selection.zai_e2e,
        )
    )


@pytest.mark.unit
def test_shared_core_change_selects_core_candidate_and_every_applicable_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["src/llm_api_adapter/adapters/structured_output.py"]
    )
    outputs = selection.github_outputs()

    assert selection.core is True
    assert selection.shared_core is True
    assert selection.core_organizations == ("openai", "anthropic", "google")
    assert all(
        outputs[f"core_{organization}_e2e"] == "true"
        for organization in ("openai", "anthropic", "google")
    )
    assert all(
        getattr(selection, f"{organization}_e2e")
        for organization in (*_EXTERNAL_ORGANIZATIONS, "infomaniak")
    )
    assert not any(
        getattr(selection, organization)
        for organization in (*_EXTERNAL_ORGANIZATIONS, "infomaniak")
    )


@pytest.mark.unit
def test_shared_e2e_harness_change_selects_all_lanes_without_candidates():
    selection = _SELECTOR.select_e2e_lanes(["tests/e2e/test_tools_auto_loop.py"])
    outputs = selection.github_outputs()

    assert selection.core is False
    assert selection.shared_core is False
    assert selection.core_organizations == ("openai", "anthropic", "google")
    assert all(
        outputs[f"core_{organization}_e2e"] == "true"
        for organization in ("openai", "anthropic", "google")
    )
    assert all(
        getattr(selection, f"{organization}_e2e")
        for organization in _EXTERNAL_ORGANIZATIONS
    )
    assert not any(
        getattr(selection, organization) for organization in _EXTERNAL_ORGANIZATIONS
    )


@pytest.mark.unit
@pytest.mark.parametrize("organization", _EXTERNAL_ORGANIZATIONS)
def test_external_manifest_change_selects_only_its_candidate_and_live_lane(
    organization: str,
) -> None:
    path = f"packages/organizations/{organization}/pyproject.toml"
    outputs = _SELECTOR.select_e2e_lanes([path]).github_outputs()

    assert outputs["core"] == "false"
    for candidate in _EXTERNAL_ORGANIZATIONS:
        expected = str(candidate == organization).lower()
        assert outputs[candidate] == expected
        assert outputs[f"{candidate}_e2e"] == expected


@pytest.mark.unit
@pytest.mark.parametrize("organization", _EXTERNAL_ORGANIZATIONS)
def test_each_external_organization_has_independent_publish_and_e2e_jobs(
    organization: str,
) -> None:
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    main_workflow = (_WORKFLOW_PATH.parent / "ci-main.yml").read_text(
        encoding="utf-8"
    )
    publish = _workflow_job(workflow, f"publish-{organization}-testpypi")
    live = _workflow_job(workflow, f"post-publish-{organization}-e2e")
    public_publish = _workflow_job(
        main_workflow, f"publish-{organization}-pypi"
    )
    api_key = f"{organization.upper()}_API_KEY"

    assert f"needs.changes.outputs.{organization} == 'true'" in publish
    assert f"packages-dir: packages/organizations/{organization}/dist/" in publish
    assert "secrets.TEST_PYPI_API_TOKEN" in publish
    assert f"publish-{organization}-testpypi" in live
    assert f"needs.changes.outputs.{organization}_e2e == 'true'" in live
    assert f"{api_key}: ${{{{ secrets.{api_key} }}}}" in live
    assert f"pytest -v --import-mode=importlib -m e2e_{organization}" in live
    assert f"test-{organization}" in public_publish
    assert f"refs/tags/{organization}-v" in public_publish
    for other in _EXTERNAL_ORGANIZATIONS:
        if other != organization:
            assert f"secrets.{other.upper()}_API_KEY" not in live


@pytest.mark.unit
def test_pull_request_workflow_has_no_provider_or_publication_credentials() -> None:
    workflow = _PR_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert "pull_request:" in workflow
    assert "  publish-" not in workflow
    assert "  post-publish-" not in workflow
    assert "secrets.TEST_PYPI_API_TOKEN" not in workflow
    assert "secrets.PYPI_API_TOKEN" not in workflow
    for organization in (
        "openai",
        "anthropic",
        "google",
        *_EXTERNAL_ORGANIZATIONS,
    ):
        assert f"secrets.{organization.upper()}_API_KEY" not in workflow


@pytest.mark.unit
@pytest.mark.parametrize(
    "organization",
    ("core", "mistral", "xai", "kimi", "qwen", "deepseek", "zai", "infomaniak"),
)
def test_main_pypi_publications_use_isolated_trusted_publish_jobs(
    organization: str,
) -> None:
    workflow = (_WORKFLOW_PATH.parent / "ci-main.yml").read_text(encoding="utf-8")
    test_job = "test" if organization == "core" else f"test-{organization}"
    tag = "v" if organization == "core" else f"{organization}-v"
    package_path = f"packages/organizations/{organization}"
    build_path = (
        "python -m build"
        if organization == "core"
        else f"python -m build {package_path}"
    )
    upload_path = "dist/" if organization == "core" else f"{package_path}/dist/"
    build = _workflow_job(workflow, f"build-{organization}-pypi")
    publish = _workflow_job(workflow, f"publish-{organization}-pypi")
    test = _workflow_job(workflow, test_job)
    workflow_permissions = workflow.split("jobs:", maxsplit=1)[0]

    assert workflow.count("id-token: write") == 8

    assert f"needs: {test_job}" in build
    assert f"refs/tags/{tag}" in build
    assert build_path in build
    assert f"name: pypi-dist-{organization}" in build
    assert "actions/upload-artifact@v4" in build
    assert f"path: {upload_path}" in build
    assert "overwrite: true" in build
    assert "id-token: write" not in build
    assert "id-token: write" not in test
    assert "id-token: write" not in workflow_permissions
    assert f"needs: [{test_job}, build-{organization}-pypi]" in publish
    assert f"refs/tags/{tag}" in publish
    assert f"name: pypi-{organization}" in publish
    publish_permissions = publish.split("    permissions:\n", maxsplit=1)[1]
    publish_permissions = publish_permissions.split("\n\n", maxsplit=1)[0]
    assert publish_permissions.strip() == "id-token: write"
    assert "actions/download-artifact@v4" in publish
    assert f"name: pypi-dist-{organization}" in publish
    assert "path: dist/" in publish
    assert "packages-dir: dist/" in publish
    assert "pypa/gh-action-pypi-publish@release/v1" in publish
    assert "attestations: true" in publish
    assert "password:" not in publish
    assert "actions/checkout" not in publish
    assert "run:" not in publish
    assert "PYPI_API_TOKEN" not in workflow


@pytest.mark.unit
def test_selector_cli_writes_github_outputs(tmp_path):
    github_output = tmp_path / "github_output"
    result = subprocess.run(
        [
            sys.executable,
            str(_SELECTOR_PATH),
            "--github-output",
            str(github_output),
        ],
        input="src/llm_api_adapter/llm_registry/organizations/openai.json\n",
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    outputs = dict(
        line.split("=", maxsplit=1)
        for line in github_output.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["core"] == "true"
    assert outputs["shared_core"] == "false"
    assert outputs["core_openai_e2e"] == "true"
    assert outputs["core_anthropic_e2e"] == "false"
    assert outputs["core_google_e2e"] == "false"
    assert "core_e2e_matrix" not in outputs
    assert outputs["kimi"] == "false"
    assert outputs["kimi_e2e"] == "false"
    assert outputs["mistral_e2e"] == "false"
    assert outputs["xai_e2e"] == "false"
    assert outputs["qwen"] == "false"
    assert outputs["qwen_e2e"] == "false"


@pytest.mark.unit
def test_core_e2e_jobs_run_after_a_skipped_core_publish_for_harness_changes():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")

    for organization in ("openai", "anthropic", "google"):
        job = workflow.split(f"  post-publish-{organization}-e2e:\n", maxsplit=1)[1]
        job = job.split("\n  post-publish-", maxsplit=1)[0]

        assert f"needs.changes.outputs.core_{organization}_e2e == 'true'" in job
        assert "needs.publish-core-testpypi.result == 'success'" in job
        assert "needs.publish-core-testpypi.result == 'skipped'" in job
        assert "needs.changes.outputs.core == 'true'" not in job


@pytest.mark.unit
def test_qwen_package_changes_select_candidate_and_e2e_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/qwen/src/llm_api_adapter_qwen/adapter.py"]
    )

    assert selection.qwen is True
    assert selection.qwen_e2e is True


@pytest.mark.unit
def test_deepseek_package_changes_select_only_its_candidate_and_e2e_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/deepseek/src/llm_api_adapter_deepseek/adapter.py"]
    )

    assert selection.core is False
    assert selection.deepseek is True
    assert selection.deepseek_e2e is True
    assert selection.kimi_e2e is False
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False
    assert selection.qwen_e2e is False


@pytest.mark.unit
def test_deepseek_package_e2e_changes_select_only_its_live_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/deepseek/tests/e2e/test_live_contract.py"]
    )

    assert selection.core is False
    assert selection.deepseek is False
    assert selection.deepseek_e2e is True
    assert selection.kimi_e2e is False
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False
    assert selection.qwen_e2e is False


@pytest.mark.unit
def test_kimi_package_changes_select_only_its_candidate_and_e2e_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/kimi/src/llm_api_adapter_kimi/adapter.py"]
    )

    assert selection.kimi is True
    assert selection.kimi_e2e is True
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False
    assert selection.qwen_e2e is False


@pytest.mark.unit
def test_kimi_package_e2e_changes_select_only_the_kimi_live_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/kimi/tests/e2e/test_live_contract.py"]
    )

    assert selection.kimi is False
    assert selection.kimi_e2e is True
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False
    assert selection.qwen_e2e is False


@pytest.mark.unit
def test_zai_package_changes_select_only_its_candidate_and_e2e_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/zai/src/llm_api_adapter_zai/adapter.py"]
    )

    assert selection.core is False
    assert selection.zai is True
    assert selection.zai_e2e is True
    assert selection.kimi_e2e is False
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False
    assert selection.qwen_e2e is False
    assert selection.deepseek_e2e is False


@pytest.mark.unit
def test_zai_package_e2e_changes_select_only_its_live_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/zai/tests/e2e/test_capability_boundaries.py"]
    )

    assert selection.core is False
    assert selection.zai is False
    assert selection.zai_e2e is True
    assert selection.kimi_e2e is False
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False
    assert selection.qwen_e2e is False
    assert selection.deepseek_e2e is False


@pytest.mark.unit
def test_qwen_candidate_e2e_job_uses_only_qwen_credentials_and_candidates():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    job = workflow.split("  post-publish-qwen-e2e:\n", maxsplit=1)[1]

    assert "needs.changes.outputs.qwen_e2e == 'true'" in job
    assert "needs.publish-core-testpypi.result == 'success'" in job
    assert "needs.publish-core-testpypi.result == 'skipped'" in job
    assert "needs.publish-qwen-testpypi.result == 'success'" in job
    assert "needs.publish-qwen-testpypi.result == 'skipped'" in job
    assert "QWEN_API_KEY: ${{ secrets.QWEN_API_KEY }}" in job
    assert "QWEN_WORKSPACE_ID: ${{ secrets.QWEN_WORKSPACE_ID }}" in job
    assert "llm-api-adapter[async,httpx]==${CORE_CANDIDATE_VERSION}" in job
    assert "llm-api-adapter-qwen[async,httpx]==${QWEN_CANDIDATE_VERSION}" in job
    assert "organization='qwen'" in job
    assert "model='qwen3.8-max'" in job
    assert "pytest -v --import-mode=importlib -m e2e_qwen" in job
    assert "MISTRAL_API_KEY" not in job
    assert "XAI_API_KEY" not in job


@pytest.mark.unit
def test_kimi_candidate_e2e_job_uses_only_kimi_credentials_and_candidates():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    job = workflow.split("  post-publish-kimi-e2e:\n", maxsplit=1)[1]
    job = job.split("\n  post-publish-", maxsplit=1)[0]

    assert "needs.changes.outputs.kimi_e2e == 'true'" in job
    assert "needs.publish-core-testpypi.result == 'success'" in job
    assert "needs.publish-core-testpypi.result == 'skipped'" in job
    assert "needs.publish-kimi-testpypi.result == 'success'" in job
    assert "needs.publish-kimi-testpypi.result == 'skipped'" in job
    assert "KIMI_API_KEY: ${{ secrets.KIMI_API_KEY }}" in job
    assert "llm-api-adapter[async,httpx]==${CORE_CANDIDATE_VERSION}" in job
    assert "llm-api-adapter-kimi[async,httpx]==${KIMI_CANDIDATE_VERSION}" in job
    assert "organization='kimi'" in job
    assert "model='kimi-k3'" in job
    assert "pytest -v --import-mode=importlib -m e2e_kimi" in job
    assert "MISTRAL_API_KEY" not in job
    assert "XAI_API_KEY" not in job
    assert "QWEN_API_KEY" not in job


@pytest.mark.unit
def test_deepseek_candidate_e2e_job_uses_only_deepseek_credentials_and_candidates():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    job = workflow.split("  post-publish-deepseek-e2e:\n", maxsplit=1)[1]

    assert "needs.changes.outputs.deepseek_e2e == 'true'" in job
    assert "needs.publish-core-testpypi.result == 'success'" in job
    assert "needs.publish-core-testpypi.result == 'skipped'" in job
    assert "needs.publish-deepseek-testpypi.result == 'success'" in job
    assert "needs.publish-deepseek-testpypi.result == 'skipped'" in job
    assert "DEEPSEEK_API_KEY: ${{ secrets.DEEPSEEK_API_KEY }}" in job
    assert "llm-api-adapter[async,httpx]==${CORE_CANDIDATE_VERSION}" in job
    assert (
        "llm-api-adapter-deepseek[async,httpx]==${DEEPSEEK_CANDIDATE_VERSION}"
        in job
    )
    assert "organization='deepseek'" in job
    assert "model='deepseek-flash'" in job
    assert "pytest -v --import-mode=importlib -m e2e_deepseek" in job
    assert (
        "--rootdir=. tests/e2e packages/organizations/deepseek/tests/e2e"
        in job
    )
    assert "KIMI_API_KEY" not in job
    assert "QWEN_API_KEY" not in job


@pytest.mark.unit
def test_mistral_candidate_e2e_job_needs_no_zai_distribution_or_secret():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    job = _workflow_job(workflow, "post-publish-mistral-e2e")

    assert "needs.changes.outputs.mistral_e2e == 'true'" in job
    assert "needs.changes.outputs.shared_core == 'true'" in job
    assert "needs.changes.outputs.mistral == 'true'" in job
    assert "needs.publish-core-testpypi.result == 'success'" in job
    assert "needs.publish-core-testpypi.result == 'skipped'" in job
    assert "needs.publish-mistral-testpypi.result == 'success'" in job
    assert "needs.publish-mistral-testpypi.result == 'skipped'" in job
    assert "MISTRAL_API_KEY: ${{ secrets.MISTRAL_API_KEY }}" in job
    assert "ZAI_API_KEY" not in job
    assert "secrets.ZAI_API_KEY" not in job
    assert (
        '"llm-api-adapter[mistral,async,httpx]==${CORE_CANDIDATE_VERSION}"'
        in job
    )
    assert (
        '"llm-api-adapter-mistral[async,httpx]==${MISTRAL_CANDIDATE_VERSION}"'
        in job
    )
    assert '"llm-api-adapter-zai[async,httpx]' not in job
    assert 'distribution("llm-api-adapter-zai")' in job
    assert "PackageNotFoundError" in job
    assert 'UniversalLLMAPIAdapter(organization="mistral", model=model' in job
    assert '"mistral-large-4"' in job
    assert "organization=\"zai\"" in job
    assert "service_provider=\"mistral\"" in job
    assert "model=\"glm-5.3-flash\"" in job
    assert (
        "pytest -v --import-mode=importlib -m e2e_mistral --rootdir=. "
        "tests/e2e"
    ) in job


@pytest.mark.unit
def test_zai_candidate_e2e_job_uses_only_zai_credentials_and_candidates():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    job_name = "  post-publish-zai-e2e:\n"
    if job_name not in workflow:
        pytest.skip("Z.ai release-candidate E2E job is added in T031")

    job = workflow.split(job_name, maxsplit=1)[1]
    job = job.split("\n  post-publish-", maxsplit=1)[0]

    assert "needs.changes.outputs.zai_e2e == 'true'" in job
    assert "needs.publish-core-testpypi.result == 'success'" in job
    assert "needs.publish-core-testpypi.result == 'skipped'" in job
    assert "needs.publish-zai-testpypi.result == 'success'" in job
    assert "needs.publish-zai-testpypi.result == 'skipped'" in job
    assert "ZAI_API_KEY: ${{ secrets.ZAI_API_KEY }}" in job
    assert "llm-api-adapter[async,httpx]==${CORE_CANDIDATE_VERSION}" in job
    assert "llm-api-adapter-zai[async,httpx]==${ZAI_CANDIDATE_VERSION}" in job
    assert "organization='zai'" in job
    assert "model='glm-5.3-flash'" in job
    assert "pytest -v --import-mode=importlib -m e2e_zai" in job
    assert (
        "--rootdir=. tests/e2e packages/organizations/zai/tests/e2e" in job
    )
    assert "KIMI_API_KEY" not in job
    assert "MISTRAL_API_KEY" not in job
    assert "XAI_API_KEY" not in job
    assert "QWEN_API_KEY" not in job
    assert "DEEPSEEK_API_KEY" not in job


@pytest.mark.unit
def test_post_publish_e2e_jobs_use_importlib_collection_mode():
    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")

    for marker in (
        "e2e_openai",
        "e2e_anthropic",
        "e2e_google",
        "e2e_kimi",
        "e2e_mistral",
        "e2e_xai",
        "e2e_qwen",
        "e2e_deepseek",
    ):
        assert f"pytest -v --import-mode=importlib -m {marker}" in workflow


@pytest.mark.unit
def test_qwen_deterministic_and_tag_workflows_cover_unit_and_integration_tests():
    workflow_dir = _REPOSITORY_ROOT / ".github" / "workflows"

    for filename in ("ci-qwen-dev.yml", "ci-qwen-main.yml"):
        workflow = (workflow_dir / filename).read_text(encoding="utf-8")
        assert "packages/organizations/qwen/**" in workflow
        assert (
            "pytest -v --ignore=packages/organizations/qwen/tests/e2e "
            "-m unit packages/organizations/qwen/tests"
        ) in workflow
        assert (
            "pytest -v --ignore=packages/organizations/qwen/tests/e2e "
            "-m integration packages/organizations/qwen/tests"
        ) in workflow
        assert "e2e_qwen" not in workflow
        assert "secrets." not in workflow

    main_workflow = (workflow_dir / "ci-main.yml").read_text(encoding="utf-8")
    assert '"qwen-v*"' in main_workflow
    assert "test-qwen:" in main_workflow
    assert "publish-qwen-pypi:" in main_workflow


@pytest.mark.unit
def test_kimi_deterministic_and_tag_workflows_cover_unit_and_integration_tests():
    workflow_dir = _REPOSITORY_ROOT / ".github" / "workflows"

    for filename in ("ci-kimi-dev.yml", "ci-kimi-main.yml"):
        workflow = (workflow_dir / filename).read_text(encoding="utf-8")
        assert "packages/organizations/kimi/**" in workflow
        assert (
            "pytest -v --ignore=packages/organizations/kimi/tests/e2e "
            "-m unit packages/organizations/kimi/tests"
        ) in workflow
        assert (
            "pytest -v --ignore=packages/organizations/kimi/tests/e2e "
            "-m integration packages/organizations/kimi/tests"
        ) in workflow
        assert "e2e_kimi" not in workflow
        assert "secrets." not in workflow

    main_workflow = (workflow_dir / "ci-main.yml").read_text(encoding="utf-8")
    assert '"kimi-v*"' in main_workflow
    assert "test-kimi:" in main_workflow
    assert "publish-kimi-pypi:" in main_workflow


@pytest.mark.unit
def test_deepseek_deterministic_workflows_cover_unit_and_integration_tests():
    workflow_dir = _REPOSITORY_ROOT / ".github" / "workflows"

    for filename in ("ci-deepseek-dev.yml", "ci-deepseek-main.yml"):
        workflow = (workflow_dir / filename).read_text(encoding="utf-8")
        assert "packages/organizations/deepseek/**" in workflow
        assert (
            "pytest -v --ignore=packages/organizations/deepseek/tests/e2e "
            "-m unit packages/organizations/deepseek/tests"
        ) in workflow
        assert (
            "pytest -v --ignore=packages/organizations/deepseek/tests/e2e "
            "-m integration packages/organizations/deepseek/tests"
        ) in workflow
        assert "e2e_deepseek" not in workflow
        assert "secrets." not in workflow

    dev_workflow = (workflow_dir / "ci-dev.yml").read_text(encoding="utf-8")
    assert ".github/workflows/ci-deepseek-dev.yml" in dev_workflow
    assert ".github/workflows/ci-deepseek-main.yml" in dev_workflow

    main_workflow = (workflow_dir / "ci-main.yml").read_text(encoding="utf-8")
    assert '"deepseek-v*"' in main_workflow
    assert "test-deepseek:" in main_workflow
    assert "publish-deepseek-pypi:" in main_workflow



@pytest.mark.unit
def test_infomaniak_package_changes_select_only_its_candidate_and_e2e_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/infomaniak/src/llm_api_adapter_infomaniak/adapter.py"]
    )
    assert selection.core is False
    assert selection.infomaniak is True
    assert selection.infomaniak_e2e is True
    assert selection.mistral_e2e is False
    assert selection.xai_e2e is False


@pytest.mark.unit
def test_infomaniak_pdf_replacement_route_selects_only_infomaniak_e2e_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/infomaniak/tests/test_attachments.py"]
    )
    assert selection.infomaniak is False
    assert selection.infomaniak_e2e is True
    assert selection.mistral_e2e is False


@pytest.mark.unit
def test_infomaniak_registration_unit_change_selects_no_candidate_or_live_lane():
    selection = _SELECTOR.select_e2e_lanes(
        ["packages/organizations/infomaniak/tests/test_registration.py"]
    )
    assert selection.infomaniak is False
    assert selection.infomaniak_e2e is False


@pytest.mark.unit
def test_infomaniak_ci_and_release_jobs_are_independent_and_pinned():
    workflow_dir = _WORKFLOW_PATH.parent
    for filename in ("ci-infomaniak-dev.yml", "ci-infomaniak-main.yml"):
        workflow = (workflow_dir / filename).read_text(encoding="utf-8")
        assert 'pytest -v -m "unit or integration" packages/organizations/infomaniak/tests' in workflow
        assert workflow.count('pytest -v -m "unit or integration"') == 1
        assert "secrets." not in workflow
        assert "e2e_infomaniak" not in workflow

    root_main = (workflow_dir / "ci-main.yml").read_text(encoding="utf-8")
    tag_test = _workflow_job(root_main, "test-infomaniak")
    public_publish = _workflow_job(root_main, "publish-infomaniak-pypi")
    gate = _workflow_job(root_main, "test-gate")
    assert "refs/tags/infomaniak-v" in tag_test
    assert "needs: [test-infomaniak, build-infomaniak-pypi]" in public_publish
    assert "refs/tags/infomaniak-v" in public_publish
    assert "needs.test-infomaniak.result" in gate

    workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
    core_publish = _workflow_job(workflow, "publish-core-testpypi")
    publish = _workflow_job(workflow, "publish-infomaniak-testpypi")
    live = _workflow_job(workflow, "post-publish-infomaniak-e2e")
    assert "wheel_digest" not in core_publish
    assert "needs.changes.outputs.infomaniak == 'true'" in publish
    assert "wheel_digest" not in publish
    assert "needs.changes.outputs.infomaniak_e2e == 'true'" in live
    assert "--no-deps --only-binary=:all:" in live
    assert "pip --isolated download" in live
    assert "--index-url https://test.pypi.org/simple/" in live
    assert '"llm-api-adapter==${CORE_CANDIDATE_VERSION}"' in live
    assert '"llm-api-adapter-infomaniak==${INFOMANIAK_CANDIDATE_VERSION}"' in live
    assert 'core_digest=$(sha256sum "$core_wheel"' in live
    assert 'infomaniak_digest=$(sha256sum "$infomaniak_wheel"' in live
    assert 'echo "core_wheel=$core_wheel sha256=$core_digest"' in live
    assert 'echo "infomaniak_wheel=$infomaniak_wheel sha256=$infomaniak_digest"' in live
    assert 'python -m pip install "${core_wheel}[infomaniak,async,httpx]" "$infomaniak_wheel"' in live
    assert 'test "$actual_sha" = "$EXPECTED_MERGE_SHA"' in live
    assert "packages/organizations/infomaniak/tests/test_attachments.py" in live

    live_job = _workflow_job(workflow, "post-publish-infomaniak-e2e")
    prefix, secret_step = live_job.split(
        "      - name: Run Infomaniak E2E tests", maxsplit=1
    )
    assert "secrets.INFOMANIAK_API_KEY" not in prefix
    assert "secrets.INFOMANIAK_PRODUCT_ID" not in prefix
    assert "secrets.INFOMANIAK_PRODUCT_ID" in secret_step
    step_env = secret_step.split("        run: |", maxsplit=1)[0]
    assert "INFOMANIAK_API_KEY: ${{ secrets.INFOMANIAK_API_KEY }}" in step_env
    assert "INFOMANIAK_PRODUCT_ID: ${{ secrets.INFOMANIAK_PRODUCT_ID }}" in step_env
    assert 'INFOMANIAK_API_KEY is not configured.' in secret_step
    assert 'test -n "$INFOMANIAK_API_KEY"' in secret_step
    assert 'test -n "$INFOMANIAK_PRODUCT_ID"' in secret_step
    assert "pytest -v --import-mode=importlib -m e2e_infomaniak" in secret_step
