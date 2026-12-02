"""Briefing files: unsafe policies and roots, and manifests that do not match what they name."""

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from anamnema.archive_models import canonical, digest
from anamnema.briefing_files import BriefFilePolicy, BriefFiles, BriefManifest, brief_file_policy
from anamnema.briefing_render import RenderedBrief
from anamnema.setup_config import SetupError


@pytest.fixture
def bundles(tmp_path):
    return BriefFiles(tmp_path / "briefings", brief_file_policy())


def test_a_file_limit_above_the_bundle_limit_is_refused():
    data = brief_file_policy().model_dump(mode="json")
    data["max_file_bytes"] = data["max_bundle_bytes"] + 1
    with pytest.raises(ValidationError, match="file limit exceeds bundle limit"):
        BriefFilePolicy.model_validate(data)


@pytest.mark.parametrize("prefix", ["tmp", ".nested/dir", ".back\\slash"])
def test_a_temporary_prefix_must_be_a_local_hidden_basename(prefix):
    data = brief_file_policy().model_dump(mode="json")
    data["temporary_prefix"] = prefix
    with pytest.raises(ValidationError, match="local hidden basename"):
        BriefFilePolicy.model_validate(data)


@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}'])
def test_a_policy_file_that_cannot_be_read_is_refused(tmp_path, content):
    path = tmp_path / "policy.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match="cannot be read or validated"):
        brief_file_policy(path)


@pytest.mark.parametrize("root", [Path("briefings"), Path("/")])
def test_the_root_must_be_an_explicit_absolute_directory_below_the_filesystem_root(root):
    root_policy = brief_file_policy()
    with pytest.raises(SetupError, match="explicit absolute non-root directory"):
        BriefFiles(root, root_policy)


@pytest.mark.parametrize("owner,pages", [("  ", 1), ("owner", 0)])
def test_a_bundle_needs_an_owner_and_at_least_one_page(bundles, owner, pages):
    rendered = RenderedBrief(("# Page\n",) * pages, (5,) * pages, (), "# Review\n")
    with pytest.raises(SetupError, match="owner or page count is invalid"):
        bundles.save(owner, rendered, {})


def test_more_pages_than_the_policy_allows_are_refused(bundles):
    count = bundles.policy.max_pages + 1
    rendered = RenderedBrief(("# Page\n",) * count, (5,) * count, (), "# Review\n")
    with pytest.raises(SetupError, match="owner or page count is invalid"):
        bundles.save("owner", rendered, {})


@pytest.mark.parametrize("identity", ["short", "g" * 64, "A" * 64])
def test_an_identity_that_is_not_a_content_digest_is_refused(bundles, identity):
    with pytest.raises(SetupError, match="not a content digest"):
        bundles.read("owner", identity)


def plant(bundles: BriefFiles, instance: str, manifest: BriefManifest) -> str:
    """Write a manifest the way a bundle would hold it, whatever it claims."""
    data = canonical(manifest.model_dump(mode="json"))
    identity = hashlib.sha256(data).hexdigest()
    folder = bundles.root / digest(instance) / identity
    for directory in (bundles.root, folder.parent, folder):
        bundles.files.directory(directory)
    bundles.files.save(folder / bundles.policy.manifest_file, data)
    return identity


def manifest_for(bundles: BriefFiles, instance: str, **changes) -> BriefManifest:
    page = bundles.policy.page_pattern.format(page=1)
    sums = {page: "0" * 64, bundles.policy.review_file: "1" * 64}
    values = {"instance": instance, "pages": (page,), "checksums": sums, "metadata": {}}
    return BriefManifest(**{**values, **changes})


def test_a_manifest_written_for_another_owner_is_not_delivered_to_this_one(bundles):
    identity = plant(bundles, "owner", manifest_for(bundles, "someone-else"))
    with pytest.raises(SetupError, match="manifest identity or owner differs"):
        bundles.read("owner", identity)


def test_a_manifest_whose_pages_are_not_the_policys_numbering_is_refused(bundles):
    odd = manifest_for(bundles, "owner", pages=("chapter-one.md",))
    identity = plant(bundles, "owner", odd)
    with pytest.raises(SetupError, match="pages differ from configured policy"):
        bundles.read("owner", identity)


def test_a_manifest_whose_file_set_is_not_its_pages_and_review_is_refused(bundles):
    page = bundles.policy.page_pattern.format(page=1)
    incomplete = manifest_for(bundles, "owner", checksums={page: "0" * 64})
    identity = plant(bundles, "owner", incomplete)
    with pytest.raises(SetupError, match="manifest file set differs"):
        bundles.read("owner", identity)
