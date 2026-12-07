import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PFAM_ID = "PF00071"
PDB_ID = "2FN4"
TARGET_COUNT = 5000
MAX_LEN = 512
OUT_DIR = Path("data") / PFAM_ID

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
RCSB_DOWNLOAD_BASE = "https://files.rcsb.org/download"


def fetch_with_retries(url, headers=None, retries=6, delay=2.0, timeout=60):
    """Fetch URL content and response headers with exponential backoff retries."""
    req = urllib.request.Request(url, headers=headers or {})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), resp.headers
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed fetching {url}: {exc}") from exc
            wait = delay * (2 ** attempt)
            print(f"Retry {attempt + 1}/{retries - 1} after error ({exc}); waiting {wait:.1f}s", flush=True)
            time.sleep(wait)


def download_file(url, dest_path, retries=6, delay=2.0):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        return
    data, _ = fetch_with_retries(url, retries=retries, delay=delay)
    dest_path.write_bytes(data)


def extract_next_link(link_header):
    if not link_header:
        return None
    match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
    return match.group(1) if match else None


def clean_sequence(seq):
    seq = "".join(ch for ch in seq.upper() if ch in VALID_AA)
    return seq if len(seq) > 0 else None


def fetch_pfam_sequences(pfam_id, target_count=5000):
    query = urllib.parse.urlencode({
        "query": f"xref:pfam-{pfam_id}",
        "format": "tsv",
        "fields": "accession,sequence",
        "size": 500,
    })
    url = f"{UNIPROT_SEARCH_URL}?{query}"

    sequences = []
    seen = set()
    page = 0

    while url and len(sequences) < target_count:
        raw_bytes, headers = fetch_with_retries(url)
        lines = raw_bytes.decode("utf-8").splitlines()
        page += 1

        # Skip the TSV header row ("Entry\tSequence").
        for line in lines[1:]:
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            acc, raw_seq = parts
            seq = clean_sequence(raw_seq)
            if seq and seq not in seen:
                seen.add(seq)
                sequences.append((acc.strip(), seq))
                if len(sequences) >= target_count:
                    break

        print(f"Page {page}: {len(sequences)}/{target_count} unique sequences", flush=True)
        url = extract_next_link(headers.get("Link"))
        time.sleep(0.2)

    return sequences


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    seqs = fetch_pfam_sequences(PFAM_ID, target_count=TARGET_COUNT)

    seq_file = OUT_DIR / "sequences.txt"
    acc_file = OUT_DIR / "accessions.txt"
    with open(seq_file, "w") as f_seq, open(acc_file, "w") as f_acc:
        for acc, seq in seqs:
            f_seq.write(seq + "\n")
            f_acc.write(f"{acc or 'UNKNOWN'}\t{len(seq)}\n")

    pdb_lower = PDB_ID.lower()
    cif_path = OUT_DIR / f"{pdb_lower}.cif"
    download_file(f"{RCSB_DOWNLOAD_BASE}/{pdb_lower}.cif", cif_path)

    lengths = [len(s) for _, s in seqs]
    info = {
        "pfam_id": PFAM_ID,
        "pdb_id": PDB_ID.upper(),
        "num_sequences": len(seqs),
        "max_model_seq_len": MAX_LEN,
        "min_seq_len": min(lengths) if lengths else 0,
        "max_seq_len": max(lengths) if lengths else 0,
        "avg_seq_len": (sum(lengths) / len(lengths)) if lengths else 0,
        "sequences_file": str(seq_file),
        "structure_file": str(cif_path),
    }
    with open(OUT_DIR / "dataset_info.json", "w") as f_info:
        json.dump(info, f_info, indent=4)


if __name__ == "__main__":
    main()