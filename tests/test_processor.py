"""
Tests for the DIALS pipeline processor.

When DIALS is not installed these tests are skipped automatically.
Run the full suite inside the conda environment from environment.yml.
"""
import pytest


dials_available = False
try:
    import dials  # type: ignore
    import dxtbx  # type: ignore
    dials_available = True
except ImportError:
    pass

pytestmark = pytest.mark.skipif(
    not dials_available,
    reason="DIALS not installed — run inside conda env (environment.yml)"
)


@pytest.fixture(scope="module")
def test_imageset():
    """Load one image from the dials centroid_test_data set."""
    from xfel.io.image_reader import get_dials_test_images, open_images
    paths = get_dials_test_images()
    if not paths:
        pytest.skip("dials-data centroid_test_data not fetched. "
                    "Run: dials.data fetch centroid_test_data")
    images = list(open_images(paths=[paths[0]]))
    assert images, "No images loaded"
    return images[0]  # (imageset, metadata)


class TestDIALSProcessor:
    def test_import(self):
        from xfel.pipeline.processor import DIALSProcessor
        proc = DIALSProcessor(hit_threshold=5)
        assert proc.hit_threshold == 5

    def test_processing_result_fields(self, test_imageset):
        from xfel.pipeline.processor import DIALSProcessor, ProcessingResult
        imageset, meta = test_imageset
        proc = DIALSProcessor(hit_threshold=1)
        result = proc.process(imageset, meta)
        assert isinstance(result, ProcessingResult)
        assert result.n_strong >= 0
        assert result.t_spotfind > 0

    def test_spotfinding_runs(self, test_imageset):
        from xfel.pipeline.processor import DIALSProcessor
        imageset, meta = test_imageset
        proc = DIALSProcessor(hit_threshold=999)  # force non-hit
        result = proc.process(imageset, meta)
        assert result.n_strong >= 0   # spotfinding ran
        assert not result.indexed     # stopped before indexing

    def test_hit_detection(self, test_imageset):
        from xfel.pipeline.processor import DIALSProcessor
        imageset, meta = test_imageset
        proc = DIALSProcessor(hit_threshold=1)
        result = proc.process(imageset, meta)
        assert result.is_hit == (result.n_strong >= 1)

    def test_total_time_positive(self, test_imageset):
        from xfel.pipeline.processor import DIALSProcessor
        imageset, meta = test_imageset
        proc = DIALSProcessor(hit_threshold=1)
        result = proc.process(imageset, meta)
        assert result.total_time > 0
