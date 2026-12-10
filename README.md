This folder contains the data tables and scripts that accompany the manuscript

## Environmental optima leave distinct signatures in microbial proteome organization

## Data Tables

| File | Content | Manuscript item |
|---|---|---|
| `Metadata.xlsx` | Curated growth characteristics and metadata of the 111 genomes. Sheet `analysis_metadata` is the main table; the other sheets give group counts, classification rules, column definitions and the evidence for each optimum. | Environmental optima dataset|
| `Descriptors.xlsx` | One row per genome: identifiers, domain, phylum, the four optima (with a flag for optima inferred from cultivation conditions or environment), GC content, and the 74 sequence-biophysical descriptors used in the analysis. | Analysis input |
| `TableS1_descriptor_statistics_74.xlsx` | Minimum, quartiles, maximum, mean, standard deviation and skewness of each of the 74 descriptors across the 111 genomes, with the symbol used in the figures. | Table S1 |
| `Predictions.xlsx` | Observed and predicted optima for every genome. Sheet `random_CV`: mean held-out prediction over 20 repeats of five-fold cross-validation. Sheet `leave_one_phylum_out`: prediction when the genome's whole phylum was withheld. | Figure 3C, Figure S9 |

## Scripts

Short, self-contained Python scripts that run directly on the tables in this folder. Install the packages in `scripts/requirements.txt` and run. 

| Script | Content| Manuscript item |
|---|---|---|
| `01_predict_optima.py` | Predicts the four optima from the 74 descriptors with ExtraTrees. | Figure 3, Figure S9 |
| `02_descriptor_groups.py` | R squared of the whole-protein descriptors and the gain when the IDR or location groups are added. | Figure 4A |
| `03_backward_prediction.py` | Predicts genome and proteome properties from the four optima. | Figure 5A |
| `04_family_selection.py` | Nested selection of descriptor families. | Figure 4B, 4C |
| `common.py` | Loads the tables and defines targets and descriptor groups. | |
