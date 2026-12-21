# genome_manager.py
# Generate a chromosome-size file from a reference genome FASTA file.

from Bio import SeqIO
from paths import REFERENCE_GENOME, resolve_path


class GenomeManager:
    def __init__(self, genome_path=REFERENCE_GENOME):
        self.genome = resolve_path(genome_path)
        self.genome_file = self.genome.with_suffix(".genome")

    def setup(self):
        if not self.genome.is_file():
            raise FileNotFoundError(f"Reference genome not found: {self.genome}")

        self.genome_file.parent.mkdir(parents=True, exist_ok=True)
        
        with self.genome_file.open("w") as out:
            for record in SeqIO.parse(str(self.genome), "fasta"):
                out.write(f"{record.id}\t{len(record.seq)}\n")