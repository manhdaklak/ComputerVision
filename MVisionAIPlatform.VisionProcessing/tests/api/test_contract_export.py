from pathlib import Path

from vision_processing.api.contract_export import DEFAULT_PATH, main, render

PROJECT = Path(__file__).resolve().parents[2]


def test_committed_contract_matches_the_code() -> None:
    committed = (PROJECT / DEFAULT_PATH).read_text(encoding="utf-8")

    assert committed == render(), "Run `vision-openapi` and commit contracts/openapi.json."


def test_contract_ignores_environment(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("VP_APP_NAME", "something-else")

    assert '"title": "something-else"' not in render()


def test_cli_writes_the_contract(tmp_path: Path) -> None:
    target = tmp_path / "out" / "openapi.json"

    main([str(target)])

    assert target.read_text(encoding="utf-8") == render()
