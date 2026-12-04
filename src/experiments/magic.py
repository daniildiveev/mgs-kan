"""Original MAGIC profile for the shared classification benchmark."""

from pydantic_settings import SettingsConfigDict

from src.experiments.classification_benchmark import BenchmarkSettings, BinaryBenchmarkRunner


class MagicSettings(BenchmarkSettings):
    model_config = SettingsConfigDict(env_prefix="MAGIC_", frozen=True)


class MagicRunner(BinaryBenchmarkRunner):
    def __init__(self, dataset, output, training, settings, tracking=None):
        super().__init__(dataset, output, training, settings, tracking,
                         profile="magic-confirmation-v1", task="magic", probability_column="p_gamma")
