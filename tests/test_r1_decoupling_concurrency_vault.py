"""Black-box acceptance tests for R1: decoupling, lazy exports, locks, and vault hygiene."""

from __future__ import annotations

import ast
import asyncio
import logging
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]


REPO_ROOT = Path(__file__).resolve().parents[1]


def _preferred_python_executable() -> str:
    """Return the workspace virtualenv Python when present, else current interpreter."""
    venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _run_python_subprocess(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Execute Python in an isolated child process inside the repository root."""
    return subprocess.run(
        [_preferred_python_executable(), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_cli_help_emits_zero_runtime_warnings() -> None:
    """Verify `python -W error::RuntimeWarning -m microllm.cli --help` exits 0 cleanly."""
    proc = _run_python_subprocess(["-W", "error::RuntimeWarning", "-m", "microllm.cli", "--help"])
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    assert "RuntimeWarning" not in proc.stderr
    assert proc.stderr.strip() == ""
    assert "usage:" in proc.stdout.lower()


def test_import_microllm_is_lazy_for_web_and_cli_modules() -> None:
    """Verify `import microllm` avoids eager web/CLI imports while PEP 562 exports work."""
    script = (
        "import json, sys, microllm\n"
        "forbidden = ['fastapi', 'starlette', 'uvicorn', 'microllm.server', 'microllm.cli']\n"
        "loaded_before = {m: (m in sys.modules) for m in forbidden}\n"
        "dir_items = dir(microllm)\n"
        "g_fn = microllm.evaluate_guardrail_in_process\n"
        "c_fn = microllm.evaluate_calibration_in_process\n"
        "g_res = g_fn('git status')\n"
        "c_res = c_fn({'logits': [[2.0, -1.0], [-1.0, 2.0], [1.5, -0.5], [-0.5, 1.5]], "
        "'labels': [0, 1, 0, 1], 'alpha': 0.1})\n"
        "loaded_after_domain = {m: (m in sys.modules) for m in forbidden}\n"
        "print(json.dumps({\n"
        "  'loaded_before': loaded_before,\n"
        "  'loaded_after_domain': loaded_after_domain,\n"
        "  'g_mod': g_fn.__module__,\n"
        "  'c_mod': c_fn.__module__,\n"
        "  'dir_has_create_app': 'create_app' in dir_items,\n"
        "  'g_safe': g_res['safe'],\n"
        "  'c_calibrated': 'q_hat' in c_res or 'conformal' in str(c_res).lower(),\n"
        "}))\n"
    )
    proc = _run_python_subprocess(["-c", script])
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    import json

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert all(not v for v in payload["loaded_before"].values()), payload["loaded_before"]
    assert all(not v for v in payload["loaded_after_domain"].values()), (
        payload["loaded_after_domain"]
    )
    assert payload["g_mod"] == "microllm.guardrail_engine"
    assert payload["c_mod"] == "microllm.guardrail_engine"
    assert payload["dir_has_create_app"] is True
    assert payload["g_safe"] is True
    assert payload["c_calibrated"] is True


def test_import_microllm_unknown_attribute_raises_attribute_error() -> None:
    """Verify PEP 562 __getattr__ raises AttributeError for nonexistent exports."""
    import microllm

    with pytest.raises(AttributeError):
        _ = microllm.nonexistent_symbol_for_r1_check  # type: ignore[attr-defined]


def test_domain_modules_import_without_microllm_server() -> None:
    """Verify domain, MCP, benchmark, and Gradio handler modules do not import server."""
    script = (
        "import json, sys\n"
        "mods = (\n"
        "  'microllm.guard',\n"
        "  'microllm.benchmarks',\n"
        "  'microllm.mcp_server',\n"
        "  'microllm.gradio_handlers',\n"
        "  'microllm.web_benchmark_suite',\n"
        ")\n"
        "for m in mods:\n"
        "    __import__(m)\n"
        "print(json.dumps({\n"
        "  'server_loaded': 'microllm.server' in sys.modules,\n"
        "  'fastapi_loaded': 'fastapi' in sys.modules,\n"
        "  'starlette_loaded': 'starlette' in sys.modules,\n"
        "}))\n"
    )
    proc = _run_python_subprocess(["-c", script])
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    import json

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["server_loaded"] is False
    assert payload["fastapi_loaded"] is False
    assert payload["starlette_loaded"] is False


def test_pyproject_scripts_point_to_cli_main() -> None:
    """Verify pyproject.toml maps microllm and micro-jev console scripts to cli:main."""
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject_data["project"]["scripts"]
    assert scripts["microllm"] == "microllm.cli:main"
    assert scripts["micro-jev"] == "microllm.cli:main"


def test_default_gear1_singleton_is_thread_safe() -> None:
    """Verify _DEFAULT_GEAR1 uses _DEFAULT_GEAR1_LOCK and initializes once under contention."""
    import microllm.guardrail_engine as ge

    assert hasattr(ge, "_DEFAULT_GEAR1_LOCK")
    assert isinstance(ge._DEFAULT_GEAR1_LOCK, type(threading.Lock()))

    init_count = 0
    original_cls = ge.FastEncoderBackend

    def _slow_init(*args: Any, **kwargs: Any) -> Any:
        nonlocal init_count
        time.sleep(0.01)
        init_count += 1
        return original_cls(*args, **kwargs)

    saved_gear1 = ge._DEFAULT_GEAR1
    try:
        ge._DEFAULT_GEAR1 = None
        barrier = threading.Barrier(8)

        with patch.object(ge, "FastEncoderBackend", side_effect=_slow_init):
            def _worker() -> Any:
                barrier.wait(timeout=5.0)
                return ge._get_default_gear1()

            with ThreadPoolExecutor(max_workers=8) as pool:
                instances = list(pool.map(lambda _: _worker(), range(8)))

        assert init_count == 1
        assert len({id(inst) for inst in instances}) == 1
    finally:
        ge._DEFAULT_GEAR1 = saved_gear1


def test_server_binds_locks_and_caches_per_app_not_at_module_import() -> None:
    """Verify server.py creates asyncio.Lock and backend caches on app.state inside create_app."""
    server_src = (REPO_ROOT / "src" / "microllm" / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(server_src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                    "_benchmark_lock",
                    "_model_loading_lock",
                }:
                    raise AssertionError(f"Module-level {target.id} must be removed from server.py")

    from microllm.server import create_app

    app1 = create_app()
    app2 = create_app()

    for app in (app1, app2):
        assert isinstance(app.state.benchmark_lock, asyncio.Lock)
        assert app.state._benchmark_lock is app.state.benchmark_lock
        assert isinstance(app.state.model_loading_lock, asyncio.Lock)
        assert app.state._model_loading_lock is app.state.model_loading_lock
        assert isinstance(app.state.neural_backends, dict)
        assert isinstance(app.state.cascade_backends, dict)

    assert app1.state.benchmark_lock is not app2.state.benchmark_lock
    assert app1.state.model_loading_lock is not app2.state.model_loading_lock
    assert app1.state.neural_backends is not app2.state.neural_backends
    assert app1.state.cascade_backends is not app2.state.cascade_backends


def test_hf_guard_sockets_does_not_monkey_patch_socket_connect() -> None:
    """Verify guard_sockets preserves socket.socket.connect and isolates only guarded threads."""
    from microllm.hf_publishing import _GUARDED_THREADS, guard_sockets

    orig_connect = socket.socket.connect

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(3.0)
    port = int(srv.getsockname()[1])

    def _accept_once() -> None:
        with suppress(OSError):
            conn, _ = srv.accept()
            conn.close()

    acceptor = threading.Thread(target=_accept_once, daemon=True)
    acceptor.start()

    guarded_blocked = False
    unguarded_succeeded = False
    connect_identity_preserved = True

    def _guarded_worker() -> None:
        nonlocal guarded_blocked, connect_identity_preserved
        with guard_sockets():
            connect_identity_preserved = (
                connect_identity_preserved and socket.socket.connect is orig_connect
            )
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.connect(("127.0.0.1", port))
            except RuntimeError as exc:
                if "offline isolation" in str(exc).lower():
                    guarded_blocked = True
            finally:
                sock.close()

    def _unguarded_worker() -> None:
        nonlocal unguarded_succeeded, connect_identity_preserved
        time.sleep(0.05)
        connect_identity_preserved = (
            connect_identity_preserved and socket.socket.connect is orig_connect
        )
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect(("127.0.0.1", port))
            unguarded_succeeded = True
        finally:
            sock.close()

    t1 = threading.Thread(target=_guarded_worker)
    t2 = threading.Thread(target=_unguarded_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    acceptor.join(timeout=2.0)
    srv.close()

    assert socket.socket.connect is orig_connect
    assert connect_identity_preserved is True
    assert guarded_blocked is True
    assert unguarded_succeeded is True
    assert threading.get_ident() not in _GUARDED_THREADS


@pytest.mark.parametrize(
    ("matched_title", "expected_token"),
    [
        ("huggingface token", "hf_test_canonical_title_token"),
        ("hugginface token", "hf_test_legacy_typo_token"),
    ],
)
def test_keepass_resolves_both_huggingface_titles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    matched_title: str,
    expected_token: str,
) -> None:
    """Verify KeePass lookup accepts both 'huggingface token' and 'hugginface token'."""
    from microllm import hf_publishing

    db_file = tmp_path / "vault.kdbx"
    key_file = tmp_path / "vault.keyx"
    db_file.write_bytes(b"mock-db")
    key_file.write_bytes(b"mock-key")
    monkeypatch.setenv("MICROLLM_KEEPASS_DB", str(db_file))
    monkeypatch.setenv("MICROLLM_KEEPASS_KEY", str(key_file))

    class _MockKeePass:
        def __init__(self, filename: str, keyfile: str | None = None) -> None:
            self.filename = filename
            self.keyfile = keyfile

        def find_entries(self, title: str = "", first: bool = True) -> Any:
            if title == matched_title:
                return SimpleNamespace(username="ci_mock_user", password=expected_token)
            return None

    fake_pykeepass = SimpleNamespace(PyKeePass=_MockKeePass)
    with patch.dict(sys.modules, {"pykeepass": fake_pykeepass}):
        token = hf_publishing._resolve_token_from_keepass()

    assert token == expected_token


def test_keepass_vault_error_logs_warning_without_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify KeePass open failures log a warning (without secrets) and return None."""
    from microllm import hf_publishing

    db_file = tmp_path / "broken.kdbx"
    key_file = tmp_path / "broken.keyx"
    db_file.write_bytes(b"corrupt")
    key_file.write_bytes(b"corrupt")
    monkeypatch.setenv("MICROLLM_KEEPASS_DB", str(db_file))
    monkeypatch.setenv("MICROLLM_KEEPASS_KEY", str(key_file))
    monkeypatch.setenv("KEEPASS_PASSWORD", "super_secret_do_not_log")

    class _FailingKeePass:
        def __init__(self, filename: str, keyfile: str | None = None) -> None:
            raise OSError("corrupt kdbx header")

    fake_pykeepass = SimpleNamespace(PyKeePass=_FailingKeePass)
    with (
        caplog.at_level(logging.WARNING, logger="microllm.hf_publishing"),
        patch.dict(sys.modules, {"pykeepass": fake_pykeepass}),
    ):
        token = hf_publishing._resolve_token_from_keepass()

    assert token is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "broken.kdbx" in combined_logs or "KeePass" in combined_logs
    assert "super_secret_do_not_log" not in combined_logs
    assert "hf_" not in combined_logs


def test_hf_jev_datasets_and_dataset_adapters_import_order_has_no_cycle() -> None:
    """Verify hf_jev_datasets and dataset_adapters import cleanly without circular ImportError."""
    script_hf_first = (
        "import microllm\n"
        "from microllm.hf_jev_datasets import list_hf_jev_ecosystem_models\n"
        "from microllm.dataset_adapters import ALL_12_HF_JEV_MODEL_DATASETS\n"
        "models = list_hf_jev_ecosystem_models()\n"
        "assert len(models) >= 4\n"
        "assert len(ALL_12_HF_JEV_MODEL_DATASETS) >= 4\n"
        "print(len(models))\n"
    )
    proc1 = _run_python_subprocess(["-c", script_hf_first])
    assert proc1.returncode == 0, f"stderr={proc1.stderr!r}\nstdout={proc1.stdout!r}"
    assert int(proc1.stdout.strip().splitlines()[-1]) >= 4

    script_adapters_first = (
        "import microllm\n"
        "from microllm.dataset_adapters import ALL_12_HF_JEV_MODEL_DATASETS\n"
        "from microllm.hf_jev_datasets import list_hf_jev_ecosystem_models\n"
        "assert len(ALL_12_HF_JEV_MODEL_DATASETS) >= 4\n"
        "assert len(list_hf_jev_ecosystem_models()) >= 4\n"
    )
    proc2 = _run_python_subprocess(["-c", script_adapters_first])
    assert proc2.returncode == 0, f"stderr={proc2.stderr!r}\nstdout={proc2.stdout!r}"

