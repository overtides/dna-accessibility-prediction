# bed_processor.py
# Clean, filter, sort, and merge genomic BED intervals.

import subprocess
from paths import resolve_path


class BedProcessor:
    VALID_CHR = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", 
                 "chr15", "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", "chr22", "chrX", "chrY"]
    
    def clean_bed(self, bed_file):
        bed_file = resolve_path(bed_file)

        if not bed_file.is_file():
            raise FileNotFoundError(f"BED file not found: {bed_file}")

        clean_bed = bed_file.with_name(f"{bed_file.stem}_clean.bed")
        regex = "^(" + "|".join(self.VALID_CHR) + ")"

        cmd = (
            f"awk '$3>$2' '{bed_file}' | "
            f"awk -v pattern='{regex}' '$1 ~ pattern' | "
            "bedtools sort -i - | "
            f"bedtools merge -i - > '{clean_bed}'"
        )

        subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")

        return clean_bed