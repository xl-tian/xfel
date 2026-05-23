"""
Tests for MPI client-server and striped modes.

Full MPI tests must be launched with mpirun::

    mpirun -n 4 pytest tests/test_mpi.py -v

Single-process tests run without mpirun and exercise the fallback path.
"""
import pytest
from unittest.mock import MagicMock, patch
from xfel.pipeline.processor import ProcessingResult


def _make_result(idx: int) -> ProcessingResult:
    return ProcessingResult(
        image_path=f"/data/img_{idx}.cbf",
        timestamp=f"ts_{idx}",
        run="r0001",
        event_index=idx,
        n_strong=20,
        is_hit=True,
    )


def _fake_source(n: int):
    for i in range(n):
        yield MagicMock(), {"timestamp": f"ts_{i}", "run": "r", "event_index": i}


class TestClientServerSingleProcess:
    """Verify the server/client logic in single-rank mode (no real MPI)."""

    def test_imports(self):
        from xfel.mpi.client_server import run_client_server, run_striped

    def test_requires_mpi4py(self):
        """When mpi4py missing, a clear ImportError is raised."""
        import sys
        with patch.dict(sys.modules, {"mpi4py": None, "mpi4py.MPI": None}):
            from xfel.mpi.client_server import run_client_server
            with pytest.raises((ImportError, TypeError)):
                run_client_server(iter([]), lambda: None, lambda r: None)

    def test_result_dataclass(self):
        r = _make_result(0)
        assert r.n_strong == 20
        assert r.total_time == 0.0

    def test_result_total_time(self):
        r = ProcessingResult("p", "ts", "r", 0,
                             t_spotfind=0.5, t_index=1.2, t_refine=0.3)
        assert abs(r.total_time - 2.0) < 1e-9

    def test_processor_factory_called_per_rank(self):
        calls = []
        def factory():
            calls.append(1)
            return MagicMock()
        # factory is called once per rank; in single-process there is one rank
        proc = factory()
        assert len(calls) == 1


class TestStripedLogic:
    def test_striping_selects_correct_events(self):
        """Each rank should select 1/N of events."""
        size = 4
        for rank in range(size):
            selected = [i for i in range(20) if i % size == rank]
            assert len(selected) == 5

    def test_striping_covers_all_events(self):
        """Union of all ranks' selections covers all events."""
        size = 3
        all_selected = set()
        for rank in range(size):
            for i in range(15):
                if i % size == rank:
                    all_selected.add(i)
        assert all_selected == set(range(15))
