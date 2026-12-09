# ecfp_cache.py
from rdkit import Chem
from rdkit.Chem import AllChem, inchi
import sqlite3
import numpy as np
import threading
import logging 
import re


_conn_lock = threading.Lock()
_cached_conn = None
_cached_path = None

logger = logging.getLogger(__name__)

def init_cache(db_path="ecfp_cache.db"):
    global _cached_conn, _cached_path
    with _conn_lock:
        target = ":memory:" if db_path is None else db_path
        # Re-connect when the path changes: a stale singleton would silently
        # run a second model's build against the first model's cache file.
        if _cached_conn is None or _cached_path != target:
            if _cached_conn is not None:
                try:
                    _cached_conn.close()
                except sqlite3.ProgrammingError:
                    pass
            # None (the default in train_conformal_regression) means an
            # ephemeral in-memory cache, not a crash in sqlite3.connect.
            _cached_conn = sqlite3.connect(target)
            _cached_path = target
            c = _cached_conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS ecfp_cache (
                    inchikey TEXT PRIMARY KEY,
                    ecfp BLOB
                )
            ''')
            c.execute('SELECT COUNT(*) FROM ecfp_cache')
            count = c.fetchone()[0]
            print(f"[ecfp_cache] Number of cached entries: {count}")
            _cached_conn.commit()
    return _cached_conn


def get_conn():
    if _cached_conn is None:
        raise RuntimeError("ECFP cache not initialized. Call init_cache() first.")
    return _cached_conn


_rx_double_bracket = re.compile(r'\[\[([^\]]+)\]\]')


def epa_to_rdkit_smiles(smi: str) -> str:
    if smi is None:
        return None
    return _rx_double_bracket.sub(r'[\1]', smi)


def smiles_to_ecfp_cached(smiles: str, radius: int = 4, n_bits: int = 2048, conn = None) -> np.ndarray:
    if conn is None:
        conn = get_conn()
    mol = Chem.MolFromSmiles(epa_to_rdkit_smiles(smiles))
    if mol is None:
        return np.zeros(n_bits, dtype=int)

    # Get InChIKey
    try:
        inchikey = inchi.MolToInchiKey(mol)
    except Exception:
        return np.zeros(n_bits, dtype=int)

    # Check cache
    if conn:
        c = conn.cursor()
        c.execute("SELECT ecfp FROM ecfp_cache WHERE inchikey=?", (inchikey,))
        row = c.fetchone()
        if row:
            return np.frombuffer(row[0], dtype=np.int8)

    # Compute ECFP
    bit_vect = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)   # same dtype as the cache-hit path
    AllChem.DataStructs.ConvertToNumpyArray(bit_vect, arr)

    # Cache result
    if conn:
        c.execute("INSERT OR REPLACE INTO ecfp_cache (inchikey, ecfp) VALUES (?, ?)", 
                  (inchikey, arr.astype(np.int8).tobytes()))
        conn.commit()

    return arr
