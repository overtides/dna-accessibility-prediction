import os

# BedProcessor: handles BED file preprocessing; it cleans, sorts, and merged BED files for valid chromosomes
class BedProcessor:
    # Valid chromosomes from the reference file
    VALID_CHR = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9", "chr10", "chr11", 
                 "chr12", "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", 
                 "chr22", "chrX", "chrY"]
    
    def clean_bed(self, bed_file):
        clean_bed = bed_file.replace(".bed", "_clean.bed")

        regex = "^(" + "|".join(self.VALID_CHR) + ")"

        cmd = f"""
        awk '$3>$2' {bed_file} |
        awk -v pattern='{regex}' '$1 ~ pattern' |
        bedtools sort -i - |
        bedtools merge -i - > {clean_bed}
        """

        os.system(cmd)

        return clean_bed