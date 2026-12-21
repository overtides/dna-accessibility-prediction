# sequence_processor.py
# Process DNA FASTA files by trimming and filtering sequences.

from Bio import SeqIO
from Bio.Seq import Seq
import random

from paths import resolve_path


class SequenceProcessor:
    def calculate_length(self, fasta_files):
        total = 0
        count = 0

        for fasta in fasta_files:
            fasta = resolve_path(fasta)

            if not fasta.is_file():
                raise FileNotFoundError(f"FASTA file not found: {fasta}")

            for record in SeqIO.parse(str(fasta),"fasta"):
                total += len(record.seq)
                count += 1

        if count > 0:
            X = round(total / count)
            print(f"Calculated average sequence length for trimming: {X}")
            return X
        
        raise ValueError("No sequences found")
            
    def trim_and_filter(self, input_fasta, output_fasta, X, max_sequences=6250):
        input_fasta = resolve_path(input_fasta)
        output_fasta = resolve_path(output_fasta)

        if not input_fasta.is_file():
            raise FileNotFoundError(f"FASTA file not found: {input_fasta}")

        output_fasta.parent.mkdir(parents=True, exist_ok=True)

        sequences = []

        for record in SeqIO.parse(str(input_fasta), "fasta"):
            seq = str(record.seq).upper()

            if len(seq) >= X and set(seq).issubset({"A", "C", "G", "T"}):
                record.seq = Seq(seq[:X])
                sequences.append(record)

        # Randomly subsample sequences when the number exceeds the limit.
        if max_sequences and len(sequences) > max_sequences:
            sequences = random.sample(sequences, max_sequences)

        SeqIO.write(sequences, str(output_fasta), "fasta")
        print(f"{len(sequences)} sequences saved: {output_fasta} (length {X})")
        
    def verify(self, fasta_file, X):
        fasta_file = resolve_path(fasta_file)

        if not fasta_file.is_file():
            raise FileNotFoundError(f"FASTA file not found: {fasta_file}")

        count = 0

        for record in SeqIO.parse(str(fasta_file), "fasta"):
            seq = str(record.seq)

            if len(seq) != X:
                raise ValueError("Error, sequence length mismatch")
            
            if not set(seq).issubset({"A", "C", "G", "T"}):
                raise ValueError("Error, invalid nucleotide detected")
            
            count += 1

        print(f"{count} sequences verified for length {X} in {fasta_file}")

    def process_multiple_lengths(self, fasta_files):
        fasta_files = [resolve_path(f) for f in fasta_files]

        X = self.calculate_length(fasta_files)

        print(f"Reference length from {fasta_files}: {X}")

        for fasta in fasta_files:
            output = fasta.with_name(f"{fasta.stem}_trimmed{fasta.suffix}")
            
            self.trim_and_filter(fasta, output, X)
            self.verify(output, X)