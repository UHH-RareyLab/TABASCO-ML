import tempfile
import pandas as pd
from typing import List
import logging
from .utils import (
    ProcessingFunction,
    ChunkingFunction,
    ChunkDataframe,
    CollectionFunction,
    ProofOfWorkCollectionFunction,
    ClusterConfig,
)
from .execute_on_sge_cluster import (
    _prepare_cluster_execution,
    _execute_on_cluster,
)
import pathlib

logger = logging.getLogger(__name__)


def execute_chunked_data(
    processing_function: ProcessingFunction,
    data: pd.DataFrame | List,
    chunk_size: int,
    use_cluster: bool,
    config: ClusterConfig,
    *function_args,
    chunking_function: ChunkingFunction = ChunkDataframe(),
    chunking_function_args: List | None = None,
    collection_function: CollectionFunction = ProofOfWorkCollectionFunction(),
):
    """Executes a function using a chunking scheme

    The data in data is chunked using <chunking_function> and then
    the function processing_function is used to process the data chunks.
    This can be done in sequence, or on the Sun Grid Engine Cluster.
    Finally the <collection_function> collects the data created by
    the processing function.

    Args:
        processing_function (ProcessingFunction): Function to process a
            chunk of data
        data (pd.DataFrame | List): data to be processed
        chunk_size int: size of the chunks the data is processed in
        use_cluster (bool): if true use SGE cluster
        config (dict): config for the cluster
        logdir (os.path.PathLike): path to write logs to
        jobname (str): name of the job
        chunking_function (ChunkingFunction, optional): function to chunk
            the data. Defaults to ChunkDataframe.
        chunking_function_args (list | None, optional): arguments that
            should be additionally be passed to the chunking
            function. Defaults to None
        collection_function (CollectionFunction, optional): function to
            collect chunked data. Defaults to ProofOfWorkCollectionFunction.

    Raises:
        ValueError: if 0 chunks were created from the data

    Returns:
        Unknown: The return type of the collection function
    """
    with tempfile.TemporaryDirectory(
        dir=config.base_config.temporary_directory_base
    ) as tmp_dir:
        tmp_dir = pathlib.Path(tmp_dir)
        if chunking_function_args is None:
            chunking_function_args = []
        number_chunks = chunking_function(
            data, chunk_size, tmp_dir, *chunking_function_args
        )
        if number_chunks == 0:
            return None
        if use_cluster:
            qsub_script = _prepare_cluster_execution(
                processing_function, number_chunks, tmp_dir, config, *function_args
            )
            _execute_on_cluster(qsub_script)
        else:
            for chunk_id in range(number_chunks):
                processing_function(chunk_id, tmp_dir, *function_args)

        collection = collection_function(tmp_dir, number_chunks)
        return collection
