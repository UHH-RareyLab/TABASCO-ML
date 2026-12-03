import os
import json
import pandas as pd
import pathlib
from tempfile import TemporaryDirectory
import subprocess
from rdkit import Chem

from .rcsb import get_smiles_from_rcsb


with open(os.path.join(os.path.dirname(__file__), "manual_smiles.json")) as f:
    MANUAL_SMILES = json.load(f)


def get_reference_smi(pdb_id, ligand_id):
    """Retrieves the reference SMILES string for a given ligand.

    This function checks if there is a manually defined SMILES string
    for the provided PDB ID. If found, it returns that along with a flag
    indicating it's from manual sources. Otherwise, it fetches the SMILES
    string from the RCSB database using the ligand ID.

    Args:
        pdb_id (str): The Protein Data Bank identifier.
        ligand_id (str): The ligand identifier used for fetching from RCSB.

    Returns:
        tuple: A tuple containing:
            - smi (str): The SMILES string of the ligand.
            - name (str): The name associated with the ligand (either pdb_id or ligand_id).
            - is_manual (bool): True if the SMILES was taken from manual sources, False otherwise.
    """
    if pdb_id in MANUAL_SMILES:
        smi = MANUAL_SMILES[pdb_id]
        name = pdb_id
        return smi, name, True
    else:
        smi = get_smiles_from_rcsb(ligand_id)
        name = ligand_id
    return smi, name, False
