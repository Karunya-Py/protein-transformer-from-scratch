"""
Build a balanced, low-redundancy dataset from the Ras superfamily.

For each subfamily: download every usable protein from UniProt, shuffle them,
and keep them one by one, skipping any that are too similar to one already kept.
"""
import gzip
import http.client
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

FAMILIES = ["Ras", "Rab", "Rho", "Ran", "Arf", "Sar1", "Rheb"]
PER_FAMILY = 1500
MIN_LEN, MAX_LEN = 100, 256
MAX_SIMILARITY = 0.3
PDB_ID = "2fn4"
SEED = 0

DATA_DIR = Path(__file__).parent / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = DATA_DIR / "ras_superfamily"


def fetch(url, retries=6):
    """Download a URL, waiting longer after each failure."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as error:
            if attempt == retries - 1:
                raise
            wait = 2 * 2 ** attempt
            print(f"failed ({error}), trying again in {wait}s", flush=True)
            time.sleep(wait)


def download_family(family):
    """Return [(accession, sequence), ...]. The download is kept in data/raw."""
    path = RAW_DIR / f"{family}.tsv.gz"
    if not path.exists():
        query = (f'family:"{family} family" AND fragment:false '
                 f"AND length:[{MIN_LEN} TO {MAX_LEN}]")
        params = urllib.parse.urlencode({
            "query": query, "format": "tsv", "fields": "accession,sequence", "compressed": "true",
        })
        path.write_bytes(fetch(f"https://rest.uniprot.org/uniprotkb/stream?{params}"))
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()[1:]
    return [tuple(line.split("\t")) for line in lines]


class SimilarityFilter:
    """
    Similarity is the Jaccard overlap of 3-letter chunks: shared / total different.
    For each chunk we remember which kept proteins contain it, so a new protein is
    only compared with the ones it shares something with.
    """

    def __init__(self):
        self.sizes = []
        self.proteins_with = defaultdict(list)

    def add_if_new(self, seq):
        chunks = {seq[i:i + 3] for i in range(len(seq) - 2)}
        shared = Counter()
        for chunk in chunks:
            shared.update(self.proteins_with[chunk])
        for protein, n in shared.items():
            if n / (len(chunks) + self.sizes[protein] - n) > MAX_SIMILARITY:
                return False
        for chunk in chunks:
            self.proteins_with[chunk].append(len(self.sizes))
        self.sizes.append(len(chunks))
        return True


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    similarity_filter = SimilarityFilter()
    dataset, counts = [], {}

    for family in FAMILIES:
        proteins = sorted(download_family(family))
        rng.shuffle(proteins)
        kept = checked = 0
        for accession, seq in proteins:
            if kept == PER_FAMILY:
                break
            checked += 1
            if similarity_filter.add_if_new(seq):
                dataset.append((accession, family, seq))
                kept += 1
        counts[family] = kept
        print(f"{family}: kept {kept} of {checked} checked ({len(proteins)} available)", flush=True)

    rng.shuffle(dataset)
    with open(OUT_DIR / "sequences.txt", "w") as f:
        f.writelines(seq + "\n" for _, _, seq in dataset)
    with open(OUT_DIR / "accessions.txt", "w") as f:
        f.writelines(f"{accession}\t{family}\t{len(seq)}\n" for accession, family, seq in dataset)

    structure = OUT_DIR / f"{PDB_ID}.cif"
    if not structure.exists():
        structure.write_bytes(fetch(f"https://files.rcsb.org/download/{PDB_ID}.cif"))

    info = {"num_sequences": len(dataset), "per_family": counts, "min_len": MIN_LEN,
            "max_len": MAX_LEN, "max_similarity": MAX_SIMILARITY, "seed": SEED, "pdb_id": PDB_ID}
    (OUT_DIR / "dataset_info.json").write_text(json.dumps(info, indent=4))
    print(f"{len(dataset)} proteins saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
