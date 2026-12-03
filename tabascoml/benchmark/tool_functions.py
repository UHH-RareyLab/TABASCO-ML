import pathlib
import pandas as pd
import subprocess
import shutil
from contextlib import chdir
from typing import List, Optional, Tuple
from rdkit import Chem
from io import StringIO
from tabascoml.parallel_utils.utils import (
    ProcessingFunction,
    CollectionFunction,
    ChunkingFunction,
)
import logging
import numpy as np
import pdbfixer
from openmm import Platform
from openmm.app.element import hydrogen
import tempfile

logger = logging.getLogger(__name__)


def get_row_info(
    row: pd.Series, capitalize: bool = True
) -> Tuple[str, str, str, Optional[str]]:
    """Extract PDB and pocket information from a DataFrame row.

    Args:
        row: DataFrame row containing 'pdb', 'name', and optionally 'hash'.
        capitalize: Whether to uppercase the returned values. Defaults to True.

    Returns:
        Tuple of (two_letters, pdb, pocket, hash_value).
    """
    two_letters = row["pdb"][:2]
    pdb = row["pdb"]
    pocket = row["name"]
    if capitalize:
        two_letters = two_letters.upper()
        pdb = pdb.upper()
        pocket = pocket.upper()
    if not "hash" in row.keys():
        return two_letters, pdb, pocket, None
    hash_value = row["hash"]
    return two_letters, pdb, pocket, hash_value


def copy_pdb_file(
    pdbfile_directory: pathlib.Path, pdb_directory: pathlib.Path, pdb: str
) -> None:
    """Copy and decompress a PDB file from the mirror.

    Copies the compressed PDB file from the mirror directory and
    decompresses it to the target directory.

    Args:
        pdbfile_directory: Directory containing compressed PDB files.
        pdb_directory: Target directory for the uncompressed PDB file.
        pdb: PDB ID used to identify the correct file.
    """
    pdb_gz_path = pathlib.Path(pdb_directory, "protein.pdb.gz")
    pdb_path = pathlib.Path(pdb_directory, "protein.pdb")
    if not pdb_gz_path.exists():
        shutil.copyfile(
            pathlib.Path(pdbfile_directory, "pdb", f"pdb{pdb.lower()}.ent.gz"),
            pdb_gz_path,
        )
    with chdir(pdb_directory):
        if not pdb_path.exists():
            subprocess.run(["gunzip", "-f", str(pdb_gz_path)], capture_output=True)


class ToolProcessingFunction(ProcessingFunction):
    """Process data chunks for external tool execution.

    Reads input data, applies the chunk function, and writes
    the results to a CSV file.
    """

    def __call__(self, chunk_id: int, tmp_dir: pathlib.Path, *args) -> None:
        """Process a single chunk of data.

        Args:
            chunk_id: Index of the chunk.
            tmp_dir: Temporary directory with the chunk files.
            *args: Additional arguments passed to the processing function.
        """
        chunk_path = pathlib.Path(tmp_dir, f"chunk_{chunk_id}.csv")
        chunk_result_path = pathlib.Path(tmp_dir, f"processed_{chunk_id + 1}.csv")

        data = pd.read_csv(chunk_path, index_col=False, dtype=str)
        result = self.chunk_function(data, *args)

        bools_csv = pd.DataFrame({"index": list(range(len(result))), "value": result})
        bools_csv.to_csv(chunk_result_path, index=False)
        logger.info("Finished calculations and wrote output file.")


class ToolCollectionFunction(CollectionFunction):
    """
    Custom collection function for aggregating chunk results.

    This class extends CollectionFunction to combine results from multiple
    processed chunks into a single unified result set.
    """

    @staticmethod
    def __call__(tmp_dir: pathlib.Path, number_chunks: int) -> pd.Series:
        """Collect and combine results from all processed chunks.

        Reads the results from all chunk processing outputs,
        validates that no chunks are missing, and returns a concatenated
        Series of boolean values indicating success/failure for each row.

        Args:
            tmp_dir (pathlib.Path): Directory containing processed chunk files.
            number_chunks (int): Total number of chunks expected.

        Returns:
            pd.Series: A pandas Series containing the aggregated results.

        Raises:
            RuntimeError: If any expected chunk results are missing.
        """
        failures = []
        results = []
        for idx in range(number_chunks):
            chunk_result_path = pathlib.Path(tmp_dir, f"processed_{idx + 1}.csv")
            if not chunk_result_path.exists():
                failures.append(idx + 1)
                continue
            chunk_csv = pd.read_csv(chunk_result_path)
            results.append(chunk_csv)
        if len(failures) > 0:
            raise RuntimeError(f"Missing data for chunks: {failures}")
        return pd.concat(results, axis=0).reset_index(drop=True)["value"]


class PDBChunkingFunction(ChunkingFunction):
    """
    Custom chunking function for organizing PDB data.

    This class extends ChunkingFunction to divide PDB data into manageable
    chunks based on PDB ID grouping, suitable for parallel processing.
    """

    @staticmethod
    def __call__(data: pd.DataFrame, chunk_size: int, tmp_dir: pathlib.Path) -> int:
        """Divide data into chunks by PDB groups.

        Organizes the input DataFrame into chunks of rows
        grouped by PDB ID, with each chunk written to a separate CSV file.

        Args:
            data (pd.DataFrame): Input data containing PDB information.
            chunk_size (int): Maximum number of PDB entries per chunk.
            tmp_dir (pathlib.Path): Directory where chunk files will be stored.

        Returns:
            int: Total number of created chunks.
        """
        if len(data) == 0:
            return 0

        if sorted(list(data["pdb"])) != list(data["pdb"]):
            raise ValueError(
                "The dataframe has to be sorted along the pdb column to preserve order!"
            )

        this_chunk = []
        chunk_idx = 0
        for _, group in data.groupby(["pdb"], sort=False):
            this_chunk.append(group)
            if len(this_chunk) >= chunk_size:
                chunk = pd.concat(this_chunk)
                chunk.to_csv(
                    pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False
                )
                this_chunk = []
                chunk_idx += 1
        if len(this_chunk) != 0:
            chunk = pd.concat(this_chunk)
            chunk.to_csv(pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False)
            chunk_idx += 1

        return chunk_idx


def _extract_single_ligand(
    executable_path: pathlib.Path,
    pdbfile_path: pathlib.Path,
    ligand_name: str,
    ligandfile_path: pathlib.Path,
) -> None:
    """Extract a single ligand from a PDB file using an external tool.

    Args:
        executable_path (pathlib.Path): Path to the ligand extraction executable.
        pdbfile_path (pathlib.Path): Path to the input PDB file.
        ligand_name (str): Name of the ligand to extract.
        ligandfile_path (pathlib.Path): Path where extracted ligand will be saved.
    """
    subprocess.run(
        [
            str(executable_path),
            "-c",
            str(pdbfile_path),
            "-l",
            ligand_name,
            "-o",
            str(pathlib.Path(*ligandfile_path.parts[:-1])),
        ],
        check=True,
        capture_output=True,
    )
    output_file = pathlib.Path(*ligandfile_path.parts[:-1], f"{ligand_name}.sdf")
    # no output was created!
    if not output_file.exists():
        return
    if str(output_file) != str(ligandfile_path):
        shutil.copyfile(output_file, ligandfile_path)


def execute_ligand_extractor(
    dataframe: pd.DataFrame,
    executable_path: pathlib.Path,
    docking_base_path: pathlib.Path,
) -> List[bool]:
    """Execute ligand extraction for all rows in a DataFrame.

    Processes each row in the input DataFrame to extract
    corresponding ligands from PDB files using an external tool.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        executable_path (pathlib.Path): Path to the ligand extractor executable.
        docking_base_path (pathlib.Path): Base directory for docking results.

    Returns:
        List[bool]: List of boolean values indicating extraction success per row.
    """
    results = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)
        pdbfile_path = pathlib.Path(docking_base_path, two_letters, pdb, "protein.pdb")
        ligandfile_path = pathlib.Path(
            docking_base_path, two_letters, pdb, pocket, "native_ligand.sdf"
        )
        if not ligandfile_path.exists():
            _extract_single_ligand(
                executable_path, pdbfile_path, pocket, ligandfile_path
            )
        results.append(ligandfile_path.exists())
    return results


def execute_unicon(
    dataframe: pd.DataFrame,
    executable_path: pathlib.Path,
    docking_base_path: pathlib.Path,
) -> List[bool]:
    """Process ligands using the Unicon tool.

    Applies the Unicon molecular processing tool to each ligand
    in the input DataFrame, generating optimized 3D structures.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        executable_path (pathlib.Path): Path to the Unicon executable.
        docking_base_path (pathlib.Path): Base directory for docking results.

    Returns:
        List[bool]: List of boolean values indicating processing success per row.
    """
    results = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, hash_value = get_row_info(row)

        docking_path = pathlib.Path(
            docking_base_path, two_letters, pdb, pocket, hash_value
        )
        docking_path.mkdir(exist_ok=True)

        sd_path = pathlib.Path(docking_path, "ligand.sdf")
        unicon_sd_path = pathlib.Path(docking_path, "unicon_ligand.sdf")

        if not unicon_sd_path.exists():
            mol = Chem.MolFromSmiles(row["usmiles"])
            with Chem.SDWriter(str(sd_path)) as writer:
                writer.write(mol)

            subprocess.run(
                [
                    str(executable_path),
                    "-i",
                    str(sd_path),
                    "--inFormat",
                    "SDF",
                    "-o",
                    str(unicon_sd_path),
                    "--outFormat",
                    "SDF",
                    "--tautomer",
                    "single",
                    "--protonation",
                    "single",
                    "--maxNofConfs",
                    "1",
                    "--conformer",
                    "1",  # fast
                    "--generate",
                    "3",  # 3D
                    "--hydrogens",
                ],
                capture_output=True,
            )
        results.append(unicon_sd_path.exists())
    return results


def jamda_preprocess(
    dataframe: pd.DataFrame,
    executable_path: pathlib.Path,
    docking_base_path: pathlib.Path,
) -> List[bool]:
    """Preprocess docking data using the JAMDA tool.

    Prepares protein-ligand complexes for docking by running
    JAMDA preprocessing, which includes pocket preparation and ligand handling.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        executable_path (pathlib.Path): Path to the JAMDA executable.
        docking_base_path (pathlib.Path): Base directory for docking results.

    Returns:
        List[bool]: List of boolean values indicating preprocessing success per row.
    """
    results = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)

        pdb_base_path = pathlib.Path(docking_base_path, two_letters, pdb)
        pocket_path = pathlib.Path(pdb_base_path, pocket)
        ncf_path = pathlib.Path(pocket_path, "preprocessed.ncf")
        pocket_pdb_path = pathlib.Path(pocket_path, "preprocessed_pocket.pdb")
        preprocessed_ligand_path = pathlib.Path(pocket_path, "preprocessed_ligand.sdf")
        csv_path = pathlib.Path(pocket_path, "preprocessing.csv")

        if not (ncf_path.exists() and pocket_pdb_path.exists() and csv_path.exists()):
            pdb_path = pathlib.Path(pdb_base_path, "protein.pdb")
            sd_path = pathlib.Path(pocket_path, "native_ligand.sdf")
            if not (pdb_path.exists() and sd_path.exists()):
                raise FileNotFoundError(
                    f"The corresponding structure defining files {pdb_path} "
                    f"and {sd_path} need to exist for preprocessing!"
                )
            output = subprocess.run(
                [
                    str(executable_path),
                    "-p",
                    str(pdb_path),
                    "-l",
                    str(sd_path),
                    "-o",
                    str(ncf_path),
                    "--output_pocket",
                    str(pocket_pdb_path),
                    "--output_ligand",
                    str(preprocessed_ligand_path),
                    # NOTE: keep cofactors and necessary water
                    "--ligand_mode",
                    "1",
                    "--water_mode",
                    "1",
                    # NOTE: I utilize Protoss to optimize hydrogens
                    # ionization and tautomers
                    "--protoss_mode",
                    "1",
                    # NOTE: remember, which ligands were removed
                    "--report_csv",
                ],
                capture_output=True,
            )
            if not output.returncode == 0:
                results.append(False)
                continue

        if ncf_path.exists() and pocket_pdb_path.exists():
            if not csv_path.exists():
                pd.read_csv(StringIO(output.stdout.decode()), sep=";").to_csv(csv_path)
            results.append(True)
        else:
            results.append(False)

    return results


def jamda_initialize(
    dataframe: pd.DataFrame,
    executable_path: pathlib.Path,
    docking_base_path: pathlib.Path,
) -> List[bool]:
    """Initialize JAMDA docking jobs.

    Sets up the initial conditions for JAMDA docking by
    preparing job resource files.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        executable_path (pathlib.Path): Path to the JAMDA executable.
        docking_base_path (pathlib.Path): Base directory for docking results.

    Returns:
        List[bool]: List of boolean values indicating initialization success per row.
    """
    results = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)

        pocket_path = pathlib.Path(docking_base_path, two_letters, pdb, pocket)
        jrf_path = pathlib.Path(pocket_path, "preprocessed.jrf")
        ncf_path = pathlib.Path(pocket_path, "preprocessed.ncf")
        pocket_pbd_path = pathlib.Path(pocket_path, "preprocessed_pocket.pdb")

        if not jrf_path.exists():
            with tempfile.TemporaryDirectory() as d:
                local_jrf = pathlib.Path(d, "preprocessed.jrf")
                local_ncf = pathlib.Path(d, "preprocessed.ncf")
                shutil.copyfile(ncf_path, local_ncf)
                local_pocket = pathlib.Path(d, "preprocessed_pocket.pdb")
                shutil.copyfile(pocket_pbd_path, local_pocket)
                output = subprocess.run(
                    [
                        str(executable_path),
                        "initialize",
                        "-p",
                        str(local_ncf),
                        "--pocket",
                        str(local_pocket),
                        "-o",
                        str(local_jrf),
                    ],
                    capture_output=True,
                )
                if not output.returncode == 0:
                    results.append(False)
                    continue
                if local_jrf.exists():
                    shutil.copyfile(local_jrf, jrf_path)

        results.append(jrf_path.exists())

    return results


def jamda_dock(
    dataframe: pd.DataFrame,
    docking_tar_path: pathlib.Path,
    docking_folder_name: str,
    docking_base_path: pathlib.Path,
) -> List[bool]:
    """Run JAMDA docking simulations.

    Executes the actual docking simulation using JAMDA for each
    row in the input DataFrame. Supports both initial docking and redocking
    (re-docking to native ligands). Success is defined by creating the output
    csv and zip files, as well as the csv file having more than one row
    (at least 1 result).

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        docking_tar_path (pathlib.Path): Path to the tar.gz jamda package.
        docking_folder_name (str): Name of the unpacked jamda folder.
        docking_base_path (pathlib.Path): Base directory for docking results.

    Returns:
        List[bool]: List of boolean values indicating docking success per row.
    """
    results = []
    with tempfile.TemporaryDirectory() as od:
        local_tar_path = pathlib.Path(od, "jamda.tar.gz")
        shutil.copyfile(docking_tar_path, local_tar_path)
        with chdir(od):
            subprocess.run(["tar", "-xf", local_tar_path], capture_output=True)
        executable_path = pathlib.Path(od, docking_folder_name, "JAMDA")
        for _, row in dataframe.iterrows():
            two_letters, pdb, pocket, hash_value = get_row_info(row)

            pocket_path = pathlib.Path(docking_base_path, two_letters, pdb, pocket)
            jrf_path = pathlib.Path(pocket_path, "preprocessed.jrf")
            docking_path = pathlib.Path(pocket_path, hash_value)
            csv_path = pathlib.Path(docking_path, "unicon_ligand_1.csv")
            zip_path = pathlib.Path(docking_path, "unicon_ligand_1.zip")
            sd_path = pathlib.Path(docking_path, "unicon_ligand.sdf")
            native_path = pathlib.Path(pocket_path, "preprocessed_ligand.sdf")

            if not (csv_path.exists() and zip_path.exists()):
                with tempfile.TemporaryDirectory() as d:
                    local_jrf = pathlib.Path(d, "preprocessed.jrf")
                    shutil.copyfile(jrf_path, local_jrf)
                    local_sd = pathlib.Path(d, "unicon_ligand.sdf")
                    shutil.copyfile(sd_path, local_sd)
                    local_docking_path = pathlib.Path(d, hash_value)

                    dock_args = [
                        str(executable_path),
                        "dock",
                        "-r",
                        str(local_jrf),
                        "-m",
                        str(local_sd),
                        "-o",
                        str(local_docking_path),
                        "--protein_output",
                        "2",  # complete protein
                    ]

                    if row["redock"]:
                        local_native = pathlib.Path(d, "preprocessed_ligand.sdf")
                        shutil.copyfile(native_path, local_native)
                        dock_args.append("--rmsd_to")
                        dock_args.append(str(local_native))

                    subprocess.run(dock_args, capture_output=True)

                    if local_docking_path.exists():
                        shutil.copytree(
                            local_docking_path, docking_path, dirs_exist_ok=True
                        )

            # check if results were generated and at least one
            # pose was generated (at least one header line and one more line)
            if csv_path.exists() and zip_path.exists():
                res = subprocess.run(
                    ["wc", "-l", str(csv_path)],
                    capture_output=True,
                )
                number_lines = int(res.stdout.split()[0].strip())
                if number_lines > 1:
                    results.append(True)
                else:
                    results.append(False)
            else:
                results.append(False)
    return results


def _binding_site_resolved(
    pdb_path: pathlib.Path,
    pocket_path: pathlib.Path,
) -> bool:
    ligand_path = pathlib.Path(pocket_path, "native_ligand.sdf")
    suppl = Chem.SDMolSupplier(str(ligand_path))
    mol = [m for m in suppl][0]
    conformer = mol.GetConformer()
    lig_positions = [conformer.GetAtomPosition(i) for i, _ in enumerate(mol.GetAtoms())]

    # only use cpu due to cluster execution
    fixer = pdbfixer.PDBFixer(str(pdb_path), platform=Platform.getPlatform("CPU"))
    if fixer.positions.unit.get_name() != "nanometer":
        raise RuntimeError(f"Fixer position had unexpected unit {fixer.positions.unit}")

    fixer.findMissingResidues()
    fixer.findMissingAtoms()

    # check for every added atom if it is bonded to a
    # binding site atom. If that is the case, the site is not
    # resolved and we do not use the structure
    try:
        new_topology, new_positions, new_atoms, _ = fixer._addAtomsToTopology(
            True, True
        )
    except AttributeError:
        # could not build the structure
        return False
    # no atoms added, so everything was alright
    if len(new_atoms) == 0:
        return True
    # see what it did with other atoms
    new_ids = [a.id for a in new_atoms]
    # identify the atoms in the binding site (near the ligand)
    prot_atoms = [a for a in new_topology.atoms()]
    site_atoms = []
    for atom in prot_atoms:
        if atom.id in new_ids:
            continue
        prot_pos = new_positions[atom.index]
        for lig_pos in lig_positions:
            if (
                np.linalg.norm(np.array(lig_pos) - (np.array(prot_pos._value) * 10))
                <= 6.5
            ):
                site_atoms.append(atom)
    # get ids of new atoms
    site_ids = [a.id for a in site_atoms]
    # check if a new atom is bonded to a site atom
    for a1, a2 in new_topology.bonds():
        if a1.element in (None, hydrogen) or a2.element in (None, hydrogen):
            continue
        if a1.id in new_ids and a2.id in site_ids:
            return False
        if a1.id in site_ids and a2.id in new_ids:
            return False
    return True


def check_binding_site_resolved(
    dataframe: pd.DataFrame,
    docking_base_path: pathlib.Path,
) -> List[bool]:
    """Check if the binding site is resolved.

    Using PDBFixer identifies missing atoms and checks if any of those
    are within the binding site.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        docking_base_path (pathlib.Path): Base directory for docking results.

    Returns:
        List[bool]: List of boolean values indicating structure fixing success per row.
    """
    results = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)
        protein_path = pathlib.Path(docking_base_path, two_letters, pdb)
        pocket_path = pathlib.Path(protein_path, pocket)
        pdb_path = pathlib.Path(protein_path, "protein.pdb")
        resolved_path = pathlib.Path(pocket_path, "resolved.info")
        if resolved_path.exists():
            with open(resolved_path) as f:
                content = f.readlines()[0].strip()
            if content == "True":
                resolved = True
            else:
                resolved = False
        else:
            resolved = _binding_site_resolved(pdb_path, pocket_path)
            with open(resolved_path, "w") as f:
                if resolved:
                    f.write("True\n\n")
                else:
                    f.write("False\n\n")
        results.append(resolved)
    return results


def _close_contact(mol_1: Chem.Mol, mol_2: Chem.Mol, threshold: float) -> bool:
    """Check for close contact between two molecules.

    Calculates the minimum distance between heavy atoms
    of two molecules to determine if they are in close proximity
    based on a specified threshold.

    Args:
        mol_1 (Chem.Mol): First molecule to check.
        mol_2 (Chem.Mol): Second molecule to check.
        threshold (float): Distance threshold for close contact (in Ångström).

    Returns:
        bool: True if molecules are in close contact, False otherwise.
    """
    conformer_1 = mol_1.GetConformer().GetPositions()
    conformer_2 = mol_2.GetConformer().GetPositions()

    for idx_1, atom_1 in enumerate(mol_1.GetAtoms()):
        if atom_1.GetSymbol() == "H":
            continue
        pos_1 = conformer_1[idx_1]
        for idx_2, atom_2 in enumerate(mol_2.GetAtoms()):
            if atom_2.GetSymbol() == "H":
                continue
            pos_2 = conformer_2[idx_2]
            distance = np.linalg.norm(pos_1 - pos_2)
            if distance < threshold:
                return True
    return False


def close_contact(
    dataframe: pd.DataFrame,
    docking_base_path: pathlib.Path,
    close_contact_threshold: float,
    ligand_extractor_path: pathlib.Path,
) -> List[bool]:
    """Check for close contact between ligands in protein pockets.

    Analyzes each pocket to determine if any non-native ligands
    are in close proximity to the native ligand based on a specified threshold.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        docking_base_path (pathlib.Path): Base directory for docking results.
        close_contact_threshold (float): Distance threshold for close contact (in Å).
        ligand_extractor_path (pathlib.Path): Path to ligand extraction executable.

    Returns:
        List[bool]: List of boolean values indicating absence of close contacts per row.
    """
    results = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)

        pdb_base_path = pathlib.Path(docking_base_path, two_letters, pdb)
        pocket_path = pathlib.Path(pdb_base_path, pocket)
        csv_path = pathlib.Path(pocket_path, "preprocessing.csv")
        close_contact_data_path = pathlib.Path(
            pocket_path, f"close_contact_{close_contact_threshold:.2f}.dat"
        )
        sd_path = pathlib.Path(pocket_path, "native_ligand.sdf")
        pdb_path = pathlib.Path(pdb_base_path, "protein.pdb")

        if close_contact_data_path.exists():
            with open(close_contact_data_path) as f:
                content = f.readlines()
                results.append("False" not in content)
        else:
            preprocessing_df = pd.read_csv(csv_path)

            ligand_mol = [m for m in Chem.SDMolSupplier(str(sd_path))][0]
            close_contact_found = False
            for _, csv_row in preprocessing_df.iterrows():
                other_ligand = csv_row["name"].upper()
                logger.debug(other_ligand)
                # ignore the ligand itself
                if other_ligand.upper() == row["name"].upper():
                    continue
                # ignore removed waters
                if other_ligand.startswith("HOH"):
                    continue
                # ignore crypton, naomi does strange things, but this
                # should never interact in a reasonable way anyway
                if (other_ligand.startswith("KR")) or ("_KR_" in other_ligand):
                    continue

                other_ligand_sd_path = pathlib.Path(
                    pocket_path, f"{csv_row["name"].upper()}_extract.sdf"
                )

                _extract_single_ligand(
                    ligand_extractor_path,
                    pdb_path,
                    csv_row["name"].upper(),
                    other_ligand_sd_path,
                )

                if not other_ligand_sd_path.exists():
                    continue

                other_mol = [m for m in Chem.SDMolSupplier(str(other_ligand_sd_path))][
                    0
                ]
                # molecules, for which construction failed tend to
                # not be relevant
                if other_mol is None:
                    continue

                if other_mol.GetNumHeavyAtoms() <= 5:
                    continue

                close_contact_found = _close_contact(
                    ligand_mol, other_mol, close_contact_threshold
                )

                if close_contact_found:
                    break

            with open(close_contact_data_path, "w") as f:
                result_str = "True\n" if close_contact_found else "False\n"
                f.write(result_str)
            results.append(not close_contact_found)

    return results


def run_siena(
    dataframe: pd.DataFrame,
    docking_base_path: pathlib.Path,
    siena_path: pathlib.Path,
    siena_db_path: pathlib.Path,
) -> List[bool]:
    """Run Siena protein-ligand binding site analysis.

    Executes the Siena tool to analyze protein-ligand complexes
    and identify potential binding sites.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        docking_base_path (pathlib.Path): Base directory for docking results.
        siena_path (pathlib.Path): Path to the Siena executable.
        siena_db_path (pathlib.Path): Path to the Siena database.

    Returns:
        List[bool]: List of boolean values indicating analysis success per row.
    """
    result = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)

        pdb_path = pathlib.Path(docking_base_path, two_letters, pdb)
        # Ensure pdb is not None before constructing paths
        if not pdb:
            logger.error(f"PDB ID is missing or empty for row: {row.to_dict()}")
            result.append(False)
            continue

        pdb_file_path = pathlib.Path(pdb_path, f"protein.pdb")
        pocket_path = pathlib.Path(pdb_path, pocket)
        ligand_path = pathlib.Path(pocket_path, "native_ligand.sdf")
        siena_results_path = pathlib.Path(pocket_path, "siena_results")
        csv_path = pathlib.Path(siena_results_path, "resultStatistic.csv")

        if not csv_path.exists():
            siena_results_path.mkdir(exist_ok=True)
            subprocess.run(
                [
                    str(siena_path),
                    "-b",
                    str(siena_db_path),
                    "-p",
                    str(pdb_file_path),
                    "-l",
                    str(ligand_path),
                    "-o",
                    str(siena_results_path),
                    # collect relatively similar sites
                    "--identity",
                    "0.7",
                    # do not collect multiple identical structures
                    "--unique_sequence",
                ],
                capture_output=True,
            )

        ensemble_path = pathlib.Path(siena_results_path, "ensemble")
        ligand_ensemble_path = pathlib.Path(siena_results_path, "ligands")
        if ensemble_path.exists():
            shutil.rmtree(ensemble_path)
        if ligand_ensemble_path.exists():
            shutil.rmtree(ligand_ensemble_path)

        result.append(csv_path.exists())

    return result


def run_siena_with_duplicate_sequences(
    dataframe: pd.DataFrame,
    docking_base_path: pathlib.Path,
    siena_path: pathlib.Path,
    siena_db_path: pathlib.Path,
) -> List[bool]:
    """Run Siena protein-ligand binding site analysis with duplicate sequences.

    Executes the Siena tool to analyze protein-ligand complexes
    and identify potential binding sites, allowing duplicate sequences.

    Args:
        dataframe (pd.DataFrame): DataFrame with docking data.
        docking_base_path (pathlib.Path): Base directory for docking results.
        siena_path (pathlib.Path): Path to the Siena executable.
        siena_db_path (pathlib.Path): Path to the Siena database.

    Returns:
        List[bool]: List of boolean values indicating analysis success per row.
    """
    result = []
    for _, row in dataframe.iterrows():
        two_letters, pdb, pocket, _ = get_row_info(row)

        pdb_path = pathlib.Path(docking_base_path, two_letters, pdb)
        # Ensure pdb is not None before constructing paths
        if not pdb:
            logger.error(f"PDB ID is missing or empty for row: {row.to_dict()}")
            result.append(False)
            continue

        pdb_file_path = pathlib.Path(pdb_path, f"protein.pdb")
        pocket_path = pathlib.Path(pdb_path, pocket)
        ligand_path = pathlib.Path(pocket_path, "native_ligand.sdf")
        siena_results_path = pathlib.Path(pocket_path, "siena_results_with_duplicate")
        csv_path = pathlib.Path(siena_results_path, "resultStatistic.csv")

        if not csv_path.exists():
            siena_results_path.mkdir(exist_ok=True)
            subprocess.run(
                [
                    str(siena_path),
                    "-b",
                    str(siena_db_path),
                    "-p",
                    str(pdb_file_path),
                    "-l",
                    str(ligand_path),
                    "-o",
                    str(siena_results_path),
                    # collect relatively similar sites
                    "--identity",
                    "0.7",
                ],
                capture_output=True,
            )

        ensemble_path = pathlib.Path(siena_results_path, "ensemble")
        ligand_ensemble_path = pathlib.Path(siena_results_path, "ligands")
        if ensemble_path.exists():
            shutil.rmtree(ensemble_path)
        if ligand_ensemble_path.exists():
            shutil.rmtree(ligand_ensemble_path)

        result.append(csv_path.exists())

    return result
