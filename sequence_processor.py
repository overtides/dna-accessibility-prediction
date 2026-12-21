from Bio import SeqIO
from Bio.Seq import Seq
import random

# Processes DNA FASTA files
class SequenceProcessor:
    # Calculates the average sequence length from all reference FASTA file, which will be used to trim the length of all
    def calculate_length(self, fasta_files):
        total = 0
        count = 0

        # Iterates through all sequences in FASTA file
        for fasta in fasta_files:
            for record in SeqIO.parse(fasta,"fasta"):
                # Accumulates total length
                total += len(record.seq)
                # Counts number of sequences
                count += 1

        # Computes the average length if sequences were found
        if count > 0:
            # Average length
            X = round(total / count)
            print(f"Calculated average sequence length for trimming: {X}")
            return X
        
        # FASTA file does not contain any sequences, cannot calculate length
        elif (count == 0):
            raise ValueError(f"No sequence found")
        
        # Indicates an error has occurred
        else:
            return 0
    
    # Trims sequences to a fixed length X and filters out invalid sequences which contain nucleotides other than A, G, C, T
    def trim_and_filter(self, input_fasta, output_fasta, X, max_sequences=6250):
        sequences = []

        for record in SeqIO.parse(input_fasta, "fasta"):
            seq = str(record.seq).upper()
            if len(seq) >= X and set(seq).issubset({"A", "C", "G", "T"}):
                record.seq = Seq(seq[:X])
                sequences.append(record)

        # Limit to max_sequences **once**, at the end
        if max_sequences and len(sequences) > max_sequences:
            sequences = random.sample(sequences, max_sequences)

        SeqIO.write(sequences, output_fasta, "fasta")
        print(f"{len(sequences)} sequences saved: {output_fasta} (length {X})")
        
    # Verifies that all sequence of a FASTA file have the expected sequence length X and only contain valid nucleotides
    def verify(self, fasta_file, X):
        # Keeps track of the number of sequences processed
        count = 0

        # Iterates through every record in FASTA file
        for record in SeqIO.parse(fasta_file, "fasta"):
            seq = str(record.seq)

            # Checks for sequence length consistence
            if len(seq) != X:
                raise ValueError("Error, sequence length mismatch")
            
            # Checks for invalid nucleotides
            if not set(seq).issubset({"A", "C", "G", "T"}):
                raise ValueError("Error, invalid nucleotide detected")
            
            # Another sequence has been processed
            count += 1

        # File has been successfully verified
        print(f"{count} sequences verified for length {X} in {fasta_file}")

    # Processes multiple FASTA files to determine the trimming length X
    def process_multiple_lengths(self, fasta_files):
        # Calculates the average sequence from all FASTA files
        X = self.calculate_length(fasta_files)

        print(f"Reference length from {fasta_files}: {X}")

        # Processes each FASTA file
        for f in fasta_files:
            output = f.replace(".fasta", "_trimmed.fasta")

            # Trims and removes invalid sequences
            self.trim_and_filter(f, output, X)

            # Ensures the output sequences are valid
            self.verify(output, X)