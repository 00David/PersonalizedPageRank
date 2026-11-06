import pytest

from src.models.page_rank_initializer import PageRankUniformInitializer


@pytest.mark.parametrize(
	"initializer", [PageRankUniformInitializer(10), PageRankUniformInitializer(5), PageRankUniformInitializer(1)]
)
def test_initialize(initializer: PageRankUniformInitializer):
	probas = initializer.initialize()
	assert len(probas) == initializer.n
	assert probas == pytest.approx(1 / initializer.n)  # for every 'probas' value
