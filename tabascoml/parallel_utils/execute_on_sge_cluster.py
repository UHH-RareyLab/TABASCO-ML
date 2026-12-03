from threadpoolctl import threadpool_limits
import os
import subprocess
import pathlib
import random
import string
import argparse
import subprocess
import logging
import dill
import time
from tabascoml.parallel_utils.utils import (
    ProcessingFunction,
    ClusterConfig,
)
from random import randint

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


def auto_gpu_selection(usage_max=0.5, mem_max=0.5):
    """Auto set CUDA_VISIBLE_DEVICES for gpu

    :param mem_max: max percentage of GPU utility
    :param usage_max: max percentage of GPU memory
    :return:
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        log = str(subprocess.check_output("nvidia-smi", shell=True)).split(r"\n")
    except Exception as e:
        print("nvidia-smi failed")
        subprocess.run(["nvidia-smi"])
        print("\n")
        raise e
    log = log[7:-1]
    gpu = 0

    # Maximum of GPUS, 4 is enough for node042
    usages, mems, amems, mem_perc = [], [], [], []
    for i in range(4):
        idx = i * 4 + 2
        if idx > log.__len__() - 1:
            break
        inf = log[idx].split("|")
        if inf.__len__() < 3:
            break
        usage = int(inf[3].split("%")[0].strip())
        usages.append(usage)
        mem_now = int(str(inf[2].split("/")[0]).strip()[:-3])
        mems.append(mem_now)
        mem_all = int(str(inf[2].split("/")[1]).strip()[:-3])
        amems.append(mem_all)
        perc = int(mem_now / mem_all * 100)
        mem_perc.append(perc)
        print(f"GPU-{gpu} : Usage:[{usage}%] Mem:{perc}%]")
        if usage < 100 * usage_max and mem_now < mem_max * mem_all:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
            print(
                "\nAuto choosing vacant GPU-%d : Memory:[%dMiB/%dMiB] , GPU-Util:[%d%%]\n"
                % (gpu, mem_now, mem_all, usage),
                flush=True,
            )
            return
        print(
            "GPU-%d is busy: Memory:[%dMiB/%dMiB] , GPU-Util:[%d%%]"
            % (gpu, mem_now, mem_all, usage)
        )
        gpu += 1
    if len(usages) == 0:
        print("\nNo free GPU found.", flush=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        print("\nNo vacant GPU\n")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "-1":
        # stagger the start of GPU jobs, so we reduce the
        # likelihood of a GPU being falsely seen as free
        time.sleep(randint(1, 60))
        try:
            auto_gpu_selection()
        except Exception:
            print("No GPU available, using no GPU.", flush=True)
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


class ClusterManager:
    """A context manager for executing cluster script

    This is a context manager that manages the execution
    of Sun Grid Engine job scripts. It is passed a path to
    an sge job script and executes the job. It ensures that
    the context manager is not left until the job is finished,
    or if an exeption occurs kills the job and exits.

    Example Usage:
    with ClusterManager(script_path) as _:
        pass

    """

    def __init__(self, qsub_script: pathlib.Path):
        self.qsub_script = qsub_script.absolute()
        self.id = None

    def keep_checking(self):
        """Keeps checking if the job id still exists

        This function checks if the job id still exists. Until it
        does not exist anymore this will not leave, ensuring that
        the execution waits until the job script is finished.
        """
        while True:
            ret = subprocess.run(
                ["qstat"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            if self.id in ret.stdout.decode("utf-8"):
                time.sleep(10)
            elif "error" in ret.stderr.decode("utf-8"):
                logger.error("Error in qstat:")
                logger.error(ret.stderr.decode("utf-8"))
                time.sleep(10)
            else:
                time.sleep(10)
                break

    def __enter__(self):
        """Submits the job and saves the id, then waits

        This function submits the job script using qsub
        and then waits until the job is finished.
        """
        subprocess.run(["chmod", "u+x", self.qsub_script])

        res = subprocess.run(["qsub", self.qsub_script], stdout=subprocess.PIPE)
        self.id = res.stdout.decode("utf-8").split()[2].split(".")[0]
        logger.info(f"Submitted {self.id}")
        time.sleep(10)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Ensures the job is stopped

        This function checks that if a job was submitted, the
        job is killed, before leaving the context.
        """
        if self.id is not None:
            subprocess.run(["qdel", self.id])
            logger.info(f"Deleted {self.id}")
            time.sleep(10)
        self.keep_checking()


def _serialize_function(
    tmp_dir: pathlib.Path, processing_function: callable, *function_args
):
    """Serializes a function and arguments

    This function serializes a function and the arguments
    that were passed using dill.

    Args:
        tmp_dir (PathLike): Path to the temporary directory, which
            the function is serialized into
        processing_function (callable): The function to be serialized.
    """
    function_path = pathlib.Path(tmp_dir, "function_serial.b")
    with open(function_path, "wb") as f:
        f.write(dill.dumps(processing_function))
    arguments_path = pathlib.Path(tmp_dir, "arguments_serial.b")
    with open(arguments_path, "wb") as f:
        f.write(dill.dumps(function_args))


def _deserialize_function(
    tmp_dir: pathlib.Path,
):
    """Deserializes the function and arguments

    Args:
        tmp_dir (pathlib.Path): Path to the temporary directory

    Returns:
        Tuple([callable, dict]): The function and the arguments
    """
    function_path = pathlib.Path(tmp_dir, "function_serial.b")
    arguments_path = pathlib.Path(tmp_dir, "arguments_serial.b")

    with open(function_path, "rb") as f:
        function = dill.loads(f.read())
    with open(arguments_path, "rb") as f:
        arguments = dill.loads(f.read())
    return function, arguments


def _create_qsub_script(
    tmp_dir: pathlib.Path,
    number_chunks: int,
    config: ClusterConfig,
):
    """Function that creates a sge submission script

    This function creates a Sun Grid Engine job script
    in the temporary directory, which can then be executed
    using a different function.

    Args:
        tmp_dir (pathlib.Path): Path of the temporary directory
        number_chunks (int): Number of chunks the data was separated
            into.
        config (ClusterConfig): Further configuration details

    Returns:
        PathLike: The path of the job script
    """
    tmp_dir = pathlib.Path(tmp_dir).absolute()
    parallel_jobs = config.parallelism
    if parallel_jobs is None:
        parallel_jobs = config.base_config.default_parallelism
    if parallel_jobs > number_chunks:
        parallel_jobs = number_chunks

    queues = config.job_queues
    if queues is None:
        queues = config.base_config.default_queues

    # use a random string to prevent temp dir clashes of jobs with the same name
    random_string = "".join(
        random.SystemRandom().choice(string.ascii_uppercase + string.digits)
        for _ in range(10)
    )
    python_script = pathlib.Path(__file__).absolute()
    venv_path = pathlib.Path(
        *pathlib.Path(__file__).absolute().parts[:-3], ".venv", "bin", "activate"
    )
    if int(config.parallel_ops) == 1:
        if config.memory_limit is not None:
            memory_string = f"#$ -l h_vmem={config.memory_limit}G\n"
            memory_string += f"#$ -l mem_free={config.memory_limit}G\n"
        else:
            memory_string = ""
        if config.allow_cuda:
            gpu_string = f"#$ -l gpus=1\n"
        else:
            gpu_string = ""
    else:
        parallel_ops = int(config.parallel_ops)
        if config.memory_limit is not None:
            memory_limit = float(config.memory_limit) / parallel_ops
            memory_string = f"#$ -l h_vmem={memory_limit:.2f}G\n"
            memory_string += f"#$ -l mem_free={memory_limit:2f}G\n"
        else:
            memory_string = ""
        if config.allow_cuda:
            gpu_string = f"#$ -l gpus={1. / parallel_ops:.2f}\n"
        else:
            gpu_string = ""
    qsub_script = (
        "#! /bin/bash\n"
        f"#$ -N {config.jobname}\n"
        f"#$ -wd {tmp_dir}\n"
        # "#$ -q 64c.q,40c.q,32c.q,16c.q,8c.q,hpc.q\n"
        f"#$ -q {queues}\n"
        f"#$ -pe smp {config.parallel_ops}\n"
        f"#$ -o {config.logdir}\n"
        f"#$ -l os={config.base_config.os}\n"
        f"{memory_string}"
        f"{gpu_string}"
        "#$ -j y\n"
        f"#$ -t 1-{number_chunks}\n"
        f"#$ -tc {parallel_jobs}\n"
        f"#$ -m as -M {config.base_config.email}\n"
        "#$ -b y\n"
        "\n"
        f"source {config.base_config.bashrc_path}\n"
        f"TMPDIR={config.base_config.temporary_directory_base}/{config.jobname}_{random_string}_$SGE_TASK_ID \n"
        f"export TMPDIR={config.base_config.temporary_directory_base}/{config.jobname}_{random_string}_$SGE_TASK_ID \n"
        f"TEMP={config.base_config.temporary_directory_base}\n"
        f"export TEMP={config.base_config.temporary_directory_base}\n"
        f"source {str(venv_path)}\n"
        "ulimit -n 4096\n"
        "\n"
        "export OPENBLAS_NUM_THREADS=1\n"
        "export MKL_NUM_THREADS=1\n"
        "export OMP_NUM_THREADS=1\n"
        "export VECLIB_MAXIMUM_THREADS=1\n"
        "export NUMEXPR_NUM_THREADS=1\n"
        # open mm parallelizes via this varible for cpu
        "export OPENMM_CPU_THREADS=1\n"
        "export JOB_CPU_CORES=${NSLOTS:-1}\n"
        "\n"
        "mkdir $TMPDIR\n"
        "\n"
        "set -e\n"
        "clean_up () {\n"
        "   ARG=$?\n"
        "   echo 'cleaning up'\n"
        "   rm -r $TMPDIR\n"
        "   exit $ARG\n"
        "}\n"
        "\n"
    )
    if not config.allow_cuda:
        qsub_script += "export CUDA_VISIBLE_DEVICES=-1\n\n"
    qsub_script += (
        "trap clean_up EXIT\n"
        f"python {python_script} --job-id $SGE_TASK_ID --tmp-dir {tmp_dir} \n\n"
    )
    # cleanup
    qsub_script += "rm -r $TMPDIR\n"

    script_path = pathlib.Path(tmp_dir, "submission.sh")
    with open(script_path, "w") as f:
        f.write(qsub_script)
    return script_path


def _prepare_cluster_execution(
    processing_function: ProcessingFunction,
    number_chunks: int,
    tmp_dir: pathlib.Path,
    config: ClusterConfig,
    *function_args,
):
    """prepares the function for execution on sge

    The function  and its arguments are serialized in
    the temporary directory. Then a sge job script is
    created and returned
    Args:
        processing_function (ProcessingFunction): Function that shall
            be executed.
        number_chunks (int): Number of chunks the data was
            separated into.
        tmp_dir (PathLike): Temporary directory for the
            job execution
        config (ClusterConfig): Configurations for the cluster execution

    Returns:
        PathLike: The Path of the job script
    """
    _serialize_function(tmp_dir, processing_function, *function_args)
    return _create_qsub_script(
        tmp_dir,
        number_chunks,
        config,
    )


def _execute_on_cluster(qsub_script: pathlib.Path):
    """Executes an SGE qsub script

    This function executes a Sun Grid Engine job script
    within a context manager. The context manager ensures
    that if an exception occurs, or the python job is stopped,
    the job is deleted. Otherwise this function simply waits
    until the job is completed.

    Args:
        qsub_script (PathLike): The path of the script that shall
            be executed
    """
    with ClusterManager(qsub_script) as manager:
        manager.keep_checking()


def execute_serialized_function(chunk_id: int, tmp_dir: str):
    """Executes the serialized function for one chunk

    The serialized function is deserialized along with
    its arguments and then executed for a single chunk.

    Args:
        chunk_id (int): index of the chunk (SGE format, 1 not 0 index)
        tmp_dir (str): Path of the temporary directory
    """
    logger.debug("in serial function execution")
    tmp_dir = pathlib.Path(tmp_dir).absolute()
    # due to counting from 1 in sge array jobs
    chunk_id -= 1

    function, function_args = _deserialize_function(tmp_dir)
    logger.debug("deserialized function")

    function(chunk_id, tmp_dir, *function_args)


if __name__ == "__main__":
    logger.info("Starting execution of python code.")

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()

    parser.add_argument("--job-id", action="store", dest="chunk_id")
    parser.add_argument("--tmp-dir", action="store", dest="tmp_dir")

    args = parser.parse_args()
    logger.debug("parsed args")

    tmp_dir_env = os.environ["TMPDIR"]
    logging.info(f"using {tmp_dir_env}")
    pathlib.Path(tmp_dir_env).mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1, user_api="blas"):
        with threadpool_limits(limits=1, user_api="openmp"):
            execute_serialized_function(int(args.chunk_id), args.tmp_dir)
