from abc import abstractmethod
import pandas as pd
import pathlib
import logging
from dataclasses import dataclass, asdict
from tabascoml.serialize.serialization import serializable
import tempfile

logger = logging.getLogger(__name__)


@serializable
@dataclass(kw_only=True, frozen=True)
class SerializableDataclass:
    """Base class for dataclasses that can be serialized."""

    def get_config(self):
        """Return the configuration dictionary for serialization.

        Returns:
            dict: Configuration dictionary representation of the instance.
        """
        return asdict(self)

    @classmethod
    def from_config(cls, config):
        """Reconstruct the dataclass from a configuration dictionary.

        Args:
            config (dict): Configuration dictionary.

        Returns:
            SerializableDataclass: Reconstructed instance.
        """
        return cls(**config)


@dataclass(kw_only=True, frozen=True)
class ClusterBaseConfig(SerializableDataclass):
    """Base configuration for SGE cluster execution.

    Attributes:
        temporary_directory_base: Base path for temporary files.
        email: Email address for job notifications.
        bashrc_path: Path to bashrc for environment setup.
        default_queues: Comma-separated list of default SGE queues.
        default_parallelism: Default number of parallel jobs.
        os: Operating system identifier.
    """

    temporary_directory_base: pathlib.Path
    email: str
    bashrc_path: pathlib.Path
    default_queues: str
    default_parallelism: int
    os: str


@dataclass(kw_only=True, frozen=True)
class LocalUseBaseConfig(SerializableDataclass):
    """Base configuration for local execution.

    Attributes:
        temporary_directory_base: Base path for temporary files.
    """

    temporary_directory_base: pathlib.Path


@dataclass(kw_only=True, frozen=True)
class ClusterConfig(SerializableDataclass):
    """Configuration for a specific SGE cluster job type.

    Attributes:
        base_config: Base cluster configuration.
        jobname: Name for the SGE job.
        logdir: Directory for job log files.
        job_queues: Override for default queues.
        parallelism: Override for default parallelism.
        allow_cuda: Whether to allow GPU access.
        parallel_ops: Number of parallel operations per job.
        memory_limit: Memory limit in MB.
    """

    base_config: ClusterBaseConfig
    jobname: str
    logdir: pathlib.Path
    job_queues: str | None = None
    parallelism: int | None = None
    allow_cuda: bool = False
    parallel_ops: int = 1
    memory_limit: int | None = None


@dataclass(kw_only=True, frozen=True)
class LocalUseConfig(ClusterConfig):
    """Configuration for local execution (no cluster).

    Attributes:
        base_config: Base local configuration.
        jobname: Always None for local execution.
        logdir: Always None for local execution.
    """

    base_config: LocalUseBaseConfig
    jobname: None = None
    logdir: None = None


EXECUTE_LOCALLY = LocalUseConfig(
    base_config=LocalUseBaseConfig(temporary_directory_base=tempfile.gettempdir())
)


class ChunkingFunction:
    """Abstract base class for chunking DataFrames."""

    @staticmethod
    @abstractmethod
    def __call__(data: pd.DataFrame, chunk_size: int, tmp_dir: pathlib.Path) -> int:
        """Chunk a DataFrame into equally sized parts.

        Args:
            data (pd.DataFrame): Data to be chunked.
            chunk_size (int): Size of individual chunks.
            tmp_dir (pathlib.Path): Path the chunks are saved to.

        Returns:
            int: The number of generated chunks.
        """
        pass


class ChunkDataframe(ChunkingFunction):
    """Chunk a DataFrame into CSV files."""

    @staticmethod
    def __call__(data: pd.DataFrame, chunk_size: int, tmp_dir: pathlib.Path) -> int:
        """Chunk a DataFrame into equally sized CSV files.

        Chunks a DataFrame into chunks of size <chunk_size> and writes
        them to CSV files in the temporary directory.

        Args:
            data: Data to be chunked.
            chunk_size: Size of individual chunks.
            tmp_dir: Path to save the data to.

        Returns:
            The number of generated chunks.
        """
        data = data.reset_index(drop=True)
        if len(data) == 0:
            return 0
        for start_idx in range(0, len(data), chunk_size):
            chunk = data.iloc[start_idx : start_idx + chunk_size]
            chunk_idx = start_idx // chunk_size
            chunk.to_csv(pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False)
        return chunk_idx + 1


class ProcessingFunction:
    """Abstract base class for processing data chunks."""

    def __init__(self, function: callable):
        """Create a ProcessingFunction instance.

        Args:
            function (callable): Function used to process a chunk.
        """
        self.chunk_function = function

    @abstractmethod
    def __call__(self, chunk_id: int, tmp_dir: pathlib.Path, *args):
        """Process a chunk of data.

        Args:
            chunk_id (int): Index of the data chunk.
            tmp_dir (pathlib.Path): Path of the temporary directory.
            *args: Additional arguments passed to the processing function.
        """
        pass


class DataframeChunkProcessing(ProcessingFunction):
    """Process DataFrame chunks by reading CSV, running a function, and saving results."""

    def __init__(self, function: callable, parse_as_str: bool = True):
        """Create a DataframeChunkProcessing instance.

        Args:
            function (callable): Function used to process a chunk.
            parse_as_str (bool): If True, read the DataFrame as strings only,
                to prevent undesired type conversions. Defaults to True.
        """
        super().__init__(function)
        self.parse_as_str = parse_as_str

    def __call__(self, chunk_id: int, tmp_dir: pathlib.Path, *args):
        """Process a chunk of data with the configured function.

        Reads a DataFrame from the temporary directory that fits the
        <chunk_id>. Then passes that DataFrame to the processing function.
        If the function returns a DataFrame, this is saved. Otherwise
        the function just creates the file as a proof of work.

        Args:
            chunk_id (int): Index of the chunk.
            tmp_dir (pathlib.Path): Temporary directory with the chunk files.
            *args: Additional arguments passed to the processing function.
        """
        logger.debug("In dataframe chunk processing call.")
        chunk_path = pathlib.Path(tmp_dir, f"chunk_{chunk_id}.csv")
        logger.debug(f"Data from: {chunk_path}")
        chunk_result_path = pathlib.Path(tmp_dir, f"processed_{chunk_id}.csv")
        logger.debug(f"Results into {chunk_result_path}")

        if self.parse_as_str:
            data = pd.read_csv(chunk_path, index_col=False, dtype=str)
        else:
            data = pd.read_csv(chunk_path, index_col=False)
        logger.debug("Loaded chunk csv")
        result = self.chunk_function(data, chunk_id, tmp_dir, *args)
        logger.debug("Ran Chunk function")

        if isinstance(result, pd.DataFrame):
            result.to_csv(chunk_result_path, index=False)
        else:
            with open(chunk_result_path, "w") as f:
                f.write("\n")

        logger.info("Finished calculations and wrote output file.")


class CollectionFunction:
    """Abstract base class for collecting results from chunked runs."""

    @staticmethod
    @abstractmethod
    def __call__(tmp_dir: pathlib.Path, number_chunks: int):
        """Collect the results of a chunked run.

        Args:
            tmp_dir (pathlib.Path): Temporary directory with the result files.
            number_chunks (int): Number of expected chunks.
        """
        pass


class DataFrameCollectionFunction(CollectionFunction):
    """Collect DataFrame results from chunked runs."""

    @staticmethod
    def __call__(tmp_dir: pathlib.Path, number_chunks: int) -> pd.DataFrame:
        """Collect the results from a chunked run into a single DataFrame.

        Reads the written result CSVs from a chunked run and combines
        them into a single DataFrame. If a result is missing, a
        ValueError is raised.

        Args:
            tmp_dir (pathlib.Path): Temporary directory.
            number_chunks (int): Number of expected chunks.

        Returns:
            pd.DataFrame: The combined results.

        Raises:
            ValueError: If a chunk is missing or could not be parsed.
        """
        chunks = []
        for idx in range(number_chunks):
            chunk_file = pathlib.Path(tmp_dir, f"processed_{idx}.csv")
            try:
                chunk = pd.read_csv(chunk_file, dtype=str)
                chunks.append(chunk)
            except Exception:
                logger.error(f"Missing data for {idx}")
        if len(chunks) != number_chunks:
            raise ValueError("Did not find results for all jobs!")
        res = pd.concat(chunks)
        res = res.reset_index(drop=True)
        return res


class ProofOfWorkCollectionFunction(CollectionFunction):
    """Verify that all chunks produced result files."""

    @staticmethod
    def __call__(tmp_dir: pathlib.Path, number_chunks: int) -> bool:
        """Check that all chunks produced result files.

        Verifies that for each chunk a CSV file was written. If not,
        raises a ValueError.

        Args:
            tmp_dir (pathlib.Path): Temporary directory.
            number_chunks (int): Number of expected chunks.

        Returns:
            bool: True if all chunk files exist.

        Raises:
            ValueError: If a chunk is missing or could not be parsed.
        """
        chunks = []
        for idx in range(number_chunks):
            chunk_file = pathlib.Path(tmp_dir, f"processed_{idx}.csv")
            if chunk_file.exists():
                chunks.append(True)
            else:
                logger.error(f"Missing data for {idx}")
                chunks.append(False)
        if not all(chunks):
            raise ValueError("Did not find results for all jobs!")
        return True
