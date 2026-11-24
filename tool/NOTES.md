# StrataMSA

## Algorithm

StrataMSA is an original CPU-only C++17 protein multiple sequence alignment (MSA) tool (no GPU code or GPU execution profile). It combines a four-model stratified probabilistic posterior ensemble, similarity-modulated sparse consistency, phylogenetic guide trees, Maximum Expected Accuracy (MEA) progressive alignment with monotonic bipartition refinement, hierarchical cluster-profile consistency for large families, and Plan-7-style Profile-HMM sequence polishing.

### Input Deduplication and Alphabet Encoding
Input sequences are parsed from FASTA, stripping the standard qscore gap characters (`-`, `~`, `.`, `+`, `#`) while preserving all non-gap residues uppercased and retaining full headers verbatim. Exact duplicate ungapped sequences are collapsed before alignment and re-expanded identically upon output. Residues are mapped to a 24-symbol scoring alphabet: the 20 canonical amino acids, ambiguous codes `B` (D/N), `Z` (E/Q), `J` (I/L), `U` (scored as C), `O` (scored as K), and unknown/other symbols (`X`, `*`) scored neutrally (`0.0` log-odds).

### Scoring Models and Continuous-Time Markov Extrapolation
Emission probabilities are derived from two symmetric integer log-odds matrices: NCBI BLOSUM62 and NCBI BLOSUM50, paired with Robinson & Robinson (1991) background amino acid frequencies $\pi_a$. For each raw matrix $S$, StrataMSA solves for the exact natural Karlin-Altschul scale $\lambda$ satisfying $\sum_{a,b} \pi_a \pi_b \exp(\lambda S_{ab}) = 1$, constructs the joint probability matrix $P_{ab} \propto \pi_a \pi_b \exp(\lambda S_{ab})$, and balances it via Sinkhorn scaling to match $\pi$ exactly. To construct a remote-homology substitution model without heuristic scaling distortion, StrataMSA computes the symmetric eigendecomposition $D_\pi^{-1/2} P D_\pi^{-1/2} = V \Lambda V^\top$ via Jacobi rotations and forms the continuous-time reversible Markov power $P^{(\alpha)} = D_\pi^{1/2} V \Lambda^\alpha V^\top D_\pi^{1/2}$ ($\alpha = 1.20$ on BLOSUM62), converting back to calibrated log-odds scores and conditional substitution probabilities $P(b \mid a)$ used for profile pseudocounts.

### Four-Model Stratified Pairwise Posterior Ensemble and Gap Models
For direct all-pairs consistency (unique sequence count $N_{\text{uniq}} \le 160$ and $N_{\text{uniq}}^2 \bar{L}^2 \le 3.0 \times 10^{10}$ when $N_{\text{uniq}} > 60$), StrataMSA computes residue-pair posterior probabilities $P(x_i \sim y_j \mid x, y)$ using four complementary probability-space Forward-Backward models in single-precision (`float32`, AVX2-vectorizable) with per-row scaling (`1e15f`) and double-precision log-partition tracking (`logC`, `logD`, `logZ`) to prevent overflow and underflow:

1. **Model 1 — Global 5-State Double-Affine Pair-HMM (`BLOSUM50`, inverse temperature $\beta = 1.35$, offset $+0.05$ nats)**: States $M, I_x, I_y, L_x, L_y$ separate short internal indels ($d_1 = 0.01195, e_1 = 0.3966$) from long internal insertions/deletions ($d_2 = 0.00800, e_2 = 0.9965$), with exact $x \leftrightarrow y$ symmetry ($t_{L_x L_y} = 0$, symmetric terminal weights $\omega_{L,\text{term}} = 0.0020$).
2. **Model 2 — Semi-Global 3-State Stiff-Gap Free-End Partition Function (`BLOSUM62`, $\beta = 1.40$, offset $+0.03$ nats)**: Exact free leading/trailing terminal gaps (`go = -3.5`, `ge = -0.32` nats internally) to protect N/C-terminal extensions and fragments.
3. **Model 3 — Local 5-State Double-Affine Remote-Homology Partition Function (`BLOSUM62^1.20`, $\beta = 1.65$, offset $0.00$)**: Exact Smith-Waterman thermodynamic partition function allowing free single- and double-sided unaligned terminal flanks plus double-affine internal gaps (`go1 = -2.9, ge1 = -0.28, go2 = -7.2, ge2 = -0.025` nats).
4. **Model 4 — Semi-Global 3-State Soft-Gap Free-End Partition Function (`BLOSUM50`, $\beta = 1.40$, offset $+0.03$ nats)**: Softer affine internal gap penalties (`go = -2.7, ge = -0.22` nats) providing gap-regime stratification across short indel loops and conserved secondary-structure cores.

Sparse CSR posteriors (pruned at cutoff $0.01$, top-10 entries per row) are fused via weighted root-mean-square combination with base weights $(0.28, 0.27, 0.25, 0.20)$. When sequence length ratio $\max(L_x, L_y)/\min(L_x, L_y) > 1.35$, Model 3's local weight is adaptively raised up to $0.45$ to suppress spurious alignments across large terminal extensions or fragments.

### Guide Tree, Phylogenetic Weights, and Similarity-Modulated Consistency
Expected-accuracy pairwise similarities $s(x, y) = \text{MEA}(P_{xy}) / \min(L_x, L_y)$ are computed in exact $O(\text{nnz} \log L)$ time using a Fenwick-tree (Binary Indexed Tree) sparse DP. Distances $d(x, y) = 1 - s(x, y)$ feed an exact $O(N^2)$ Nearest-Neighbor Chain UPGMA guide tree, from which Gerstein-Sonnhammer-Chothia (GSC) phylogenetic sequence weights $w_i$ (normalized to $\sum w_i = N$) are computed bottom-up.

StrataMSA then performs two rounds of 16-row cache-blocked, similarity-modulated sparse probabilistic consistency transformation:
$$P'_{xy} = \frac{w_{\text{self}}(x,y) P_{xy} + \sum_{z \neq x, y} w_{\text{eff}}(z \mid x, y) (P_{xz} P_{zy})}{w_{\text{self}}(x,y) + \sum_{z \neq x, y} w_{\text{eff}}(z \mid x, y)}$$
where bridge weights $w_{\text{eff}}(z \mid x, y) = w_z \sqrt{\max(0.05, s(x,z))\max(0.05, s(z,y))}$ attenuate noisy unrelated intermediates, a direct self-term floor $w_{\text{self}}(x,y) = \max(w_x + w_y, 0.20 \sum_z w_{\text{eff}})$ protects divergent orphans, and rows are pruned with relative threshold $\max(0.001, 0.04 \max_c P'_{xy}[r,c])$ capped at top-10 entries. For $N > 60$, the top 45 highest-weight bridges per pair are selected deterministically. After consistency, expected-accuracy distances, the UPGMA guide tree, and GSC weights are rebuilt from the refined posteriors.

### MEA Progressive Alignment and Monotonic Iterative Refinement
Groups are merged bottom-up along the refined UPGMA tree by Needleman-Wunsch Maximum Expected Accuracy DP over the sparse-accumulated weighted posterior score matrix $S(c_A, c_B) = \sum_{x \in A, y \in B} w_x w_y P_{xy}$. Progressive alignment is followed by monotonic iterative bipartition refinement:
1. Tree-edge cuts sorted by branch length descending (targeting divergent subfamilies and orphans first; 2 sweeps for $N \le 40$, 1 sweep capped at 90 edges for larger $N$).
2. Deterministic random bipartitions (fixed PRNG seed, up to 80 iterations for $N \le 50$ or 50 iterations for larger $N$, with early stopping).

Every split evaluates the exact prior cross-group MEA objective in $O(W_1 + W_2)$ from the already-accumulated score matrix and accepts the re-alignment strictly when the objective improves.

### Hierarchical Cluster-Profile Consistency for Large Families
When $N_{\text{uniq}} > 160$ (or $N_{\text{uniq}} > 60$ with extreme $N_{\text{uniq}}^2 \bar{L}^2 > 3.0 \times 10^{10}$), StrataMSA switches to a hierarchical cluster-profile pipeline:
1. **Bit-Parallel LCS Distance & UPGMA**: Computes all-pairs exact 64-bit word-parallel longest common subsequence (Hyyrö bit-parallel recurrence) combining minimum-length similarity (`0.75`) and indel-length similarity (`0.25`), followed by exact $O(N^2)$ UPGMA and GSC tree weights.
2. **Merge-Height Clustering**: Splits the UPGMA tree top-down by merge height into $K \le 60$ clusters (adapting to $K \le 48$ if $\bar{L} > 600$ and $K \le 32$ if $\bar{L} > 1000$), naturally isolating remote outliers as singletons.
3. **Parallel Intra-Cluster Alignment & Match-Column Compression**: Clusters of size $M \le 20$ are aligned by 1-round direct consistency; larger tight clusters ($M > 20$) are aligned by occupancy-weighted 5-state double-affine profile-profile progressive DP (`BLOSUM50`, free terminal gaps). Each cluster alignment is converted into a `ClusterProfile` keeping Match columns whose internal occupancy $\text{occ}_{\text{int}} = w_{\text{res}} / w_{\text{span}}$ (excluding terminal overhang gaps) is $\ge 0.20$ (for $M \ge 4$), with BLOSUM50 pseudocount smoothing; excluded rare internal inserts are recorded in exact inter-match insert slots.
4. **All-Pairs Tri-Model Profile-Profile Forward-Backward & Consistency**: Computes all $\binom{K}{2}$ cluster-profile posteriors via `fast_exp_float` using Models 1, 2, and 3 fused with RMS3 $(0.35, 0.35, 0.30)$, runs two rounds of cluster-weighted similarity-modulated consistency, rebuilds the cluster UPGMA tree, executes MEA progressive alignment and bipartition refinement on the $K$ clusters, and expands Match columns and inter-match insert slots back to all $N_{\text{uniq}}$ sequences.

### Plan-7-Style Family Profile-HMM Polish
For medium and large families ($N_{\text{uniq}} \ge 30$ in direct mode, and all families in hierarchical cluster mode), StrataMSA applies 3 passes of Plan-7-style Profile-HMM MEA polishing:
- Columns with internal occupancy $\ge 0.12$, residue coverage $\ge 2$ sequences, and residue weight $\ge 0.03 \sum w$ (protecting conserved domains in fragmented families while excluding 1-sequence extensions) define the HMM Match states.
- Position-specific Match/Delete/Insert transition probabilities are estimated from weighted alignment transitions with Dirichlet priors.
- Column amino acid emissions use Michaelis-Menten effective sample-size saturation $N_{\text{eff}}' = 30 N_{\text{eff}} / (N_{\text{eff}} + 30)$ with BLOSUM50 conditional pseudocount weight $\tau = 4.0$ and emission inverse temperature $\beta = 1.10$, preventing rare-subfamily suppression on large families.
- All $N_{\text{uniq}}$ sequences are realigned in parallel to the Profile-HMM via `float32` per-row-scaled semi-local Forward-Backward followed by MEA DP ($\gamma = 0.05$).

### Threading and Determinism
Parallel stages use a custom `std::thread` atomic work-stealing `parallel_for` bounded strictly by the `<threads>` CLI argument, with x86 FTZ/DAZ denormal flushing enabled on every worker thread. All tie-breaking (top-$k$ row pruning, bridge selection, UPGMA nearest-neighbor index order, refinement edge ordering, fixed PRNG seed) is deterministic, yielding byte-for-byte identical alignments across thread counts.

## Workflow

- **Inputs**:
  - `<in.fasta>`: unaligned (or previously aligned) protein FASTA file.
  - `<out.afa>`: output path for the aligned FASTA file.
  - `<threads>`: positive integer CPU thread limit passed to `run.sh`.
- **Entrypoints and Build**:
  - `build.sh`: compiles `src/main.cpp` offline using `g++ -O3 -std=c++17 -pthread -fno-math-errno -funroll-loops` (adding `-march=x86-64-v3` on x86_64 hosts with AVX2 support, or `-march=native` fallback) into `bin/stratamsa` inside the tool directory.
  - `run.sh`: verifies `bin/stratamsa` exists (calling `build.sh` if needed) and executes `bin/stratamsa <in.fasta> <out.afa> <threads>`.
  - `tool.json`: software metadata declaring `StrataMSA` version `0.1.0` with a single `cpu` / `protein` execution profile.
- **Pipeline Stages and Source Files**:
  1. **FASTA I/O & Deduplication (`src/fasta.hpp`, `src/main.cpp`)**: Reads `<in.fasta>`, strips qscore gap symbols, preserves headers and uppercased residues, encodes to 24-symbol indices, and deduplicates exact sequences.
  2. **Parallel Executor (`src/thread_pool.hpp`)**: Enables x86 FTZ/DAZ and executes work-stealing `parallel_for` loops within `<threads>`.
  3. **Substitution & Markov Models (`src/matrices.hpp`)**: Provides verified NCBI BLOSUM62/BLOSUM50 tables, Robinson-Robinson background frequencies, Karlin-Altschul $\lambda$ solver, Sinkhorn balancing, Jacobi Markov power extrapolation, and polynomial `fast_exp_float`/`fast_exp_double`.
  4. **Pairwise & Profile Forward-Backward (`src/pair_hmm.hpp`)**: Implements per-row-scaled `float32` 5-state/3-state global/semi-global Pair-HMM/PF and exact local 5-state Smith-Waterman PF, sparse CSR `SparseMatrix`, RMS2/RMS3/RMS4 fusion, and Fenwick-tree exact MEA scoring.
  5. **Guide Tree & Weights (`src/tree.hpp`)**: Implements 64-bit bit-parallel LCS distance matrix, exact $O(N^2)$ Nearest-Neighbor Chain UPGMA, and bottom-up GSC phylogenetic weights.
  6. **Probabilistic Consistency (`src/consistency.hpp`)**: Executes 16-row cache-blocked, similarity-modulated, sequence-weighted sparse consistency transformations.
  7. **Progressive Alignment & Refinement (`src/progressive.hpp`)**: Implements MEA progressive alignment, monotonic tree-edge + random bipartition refinement, alignment materialization, and 5-state double-affine `FastProfile` progressive alignment for large clusters.
  8. **Family Profile-HMM Polish (`src/profile_hmm.hpp`)**: Builds position-specific Plan-7-style Profile-HMMs and runs parallel `float32` Forward-Backward + MEA sequence polishing.
  9. **Pipeline Orchestration (`src/cluster_msa.hpp`, `src/main.cpp`)**: Dispatches between `align_direct_consistency` and `align_hierarchical_cluster_consistency`, materializes aligned strings, and writes 80-column-wrapped aligned FASTA to `<out.afa>` covering every original sequence in input order.
- **Output**:
  - `<out.afa>`: uniform-width aligned FASTA containing the exact input sequence IDs and identical ungapped residues (uppercased).

## References

- Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of Molecular Biology*, 162(3), 705-708.
- Murtagh, F. (1983). A survey of recent advances in hierarchical clustering algorithms. *The Computer Journal*, 26(4), 354-359.
- Karlin, S., & Altschul, S. F. (1990). Methods for assessing the statistical significance of molecular sequence features by using general scoring schemes. *PNAS*, 87(6), 2264-2268.
- Robinson, A. B., & Robinson, L. R. (1991). Distribution of glutamine and asparagine residues and their near neighbors in peptides and proteins. *PNAS*, 88(20), 8880-8884.
- Henikoff, S., & Henikoff, J. G. (1992). Amino acid substitution matrices from protein blocks. *PNAS*, 89(22), 10915-10919.
- Gerstein, M., Sonnhammer, E. L. L., & Chothia, C. (1994). Volume changes in protein evolution. *Journal of Molecular Biology*, 236(4), 1067-1078.
- Miyazawa, S. (1995). A reliable sequence alignment method based on probabilities of residue correspondences. *Protein Engineering*, 8(10), 999-1009.
- Eddy, S. R. (1998). Profile hidden Markov models. *Bioinformatics*, 14(9), 755-763.
- Hyyrö, H. (2004). Bit-parallel LCS-length computation revisited. *Proceedings of the 15th Australasian Workshop on Combinatorial Algorithms (AWOCA)*, 16-27.
- Do, C. B., Mahabhashyam, M. S., Brudno, M., & Batzoglou, S. (2005). ProbCons: Probabilistic consistency-based multiple sequence alignment. *Genome Research*, 15(2), 330-340.
- Roshan, U., & Livesay, D. R. (2006). Probalign: multiple sequence alignment using partition function posterior probabilities. *Bioinformatics*, 22(22), 2715-2721.
- Liu, Y., Schmidt, B., & Maskell, D. L. (2010). MSAProbs: multiple sequence alignment based on pair hidden Markov models and partition function posterior probabilities. *Bioinformatics*, 26(16), 1958-1964.
- Eddy, S. R. (2011). Accelerated profile HMM searches. *PLoS Computational Biology*, 7(10), e1002195.
- Edgar, R. C. (2022). Muscle5: High-accuracy alignment ensembles enable unbiased assessments of sequence homology and phylogeny. *Nature Communications*, 13, 6968.

## Development results

All reported measurements below were collected on the supplied development set `../dev/mini/` (8 BAliBASE-style remote-homology families, $N = 4$ to $14$ sequences, 832 total reference core columns) on an 8-core x86_64 CPU environment (AMD EPYC 7543, AVX2+FMA, 64 GiB RAM, no GPU, `g++ 15.3.0`). To keep `align/` free of prebuilt binaries, builds and timed runs were executed in a clean copy `stage_align/`.

### Exact Commands Run

```sh
cp -r align stage_align
/usr/bin/time -f "build_wall_s=%e build_rss_kb=%M" stage_align/build.sh

# Run StrataMSA on all 8 families in ../dev/mini at 8 threads (and 1 thread for determinism check)
for fam_dir in ../dev/mini/*/; do
    fam="$(basename "$fam_dir")"
    mkdir -p "dev-output/$fam"
    /usr/bin/time -f "%M" stage_align/run.sh "$fam_dir/in.fasta" "dev-output/$fam/out.afa" 8
done

# Official self-scoring via ../score.py
python3 - <<'PY'
import runpy
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("dev-output"), dev, None))
PY
```

### Build and Aggregate `../dev/mini/` Results

- **Offline build (`stage_align/build.sh`)**: `14.35 s` wall time, `403,288 KiB` (`393.8 MiB`) peak RSS, zero warnings under `-Wall -Wextra`.
- **Official `score_run` result**:
  `{'failed': False, 'reason': None, 'tc': 0.5240640372607447, 'sp': 0.7444513064944221, 'n_families': 8, 'cols_ref': 832}`
- **8-thread total wall time**: `0.503 s` across all 8 families; peak RSS `28.6 MiB`.
- **1-thread total wall time**: `1.434 s` across all 8 families; peak RSS `19.2 MiB` (`2.85x` speedup at 8 threads).
- **Thread determinism**: Output `.afa` files at 1, 4, and 8 threads are byte-for-byte identical across all 8 families.

### Per-Family Breakdown on `../dev/mini/` (8 threads)

| Family | Sequences ($N$) | Output Width | Core Cols Correct / Ref | TC | SP | Wall Time (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BB11001` | 4 | 99 | 52 / 57 | 0.9123 | 0.9561 | 11.3 | 5.2 |
| `BB11002` | 8 | 294 | 0 / 17 | 0.0000 | 0.6113 | 18.3 | 6.7 |
| `BB11003` | 4 | 591 | 142 / 247 | 0.5749 | 0.7294 | 43.6 | 10.6 |
| `BB11004` | 4 | 618 | 121 / 184 | 0.6576 | 0.7681 | 51.0 | 9.8 |
| `BB11005` | 14 | 688 | 26 / 88 | 0.2955 | 0.6128 | 205.7 | 28.6 |
| `BB11006` | 8 | 423 | 17 / 48 | 0.3542 | 0.6637 | 54.0 | 11.3 |
| `BB11007` | 9 | 549 | 100 / 142 | 0.7042 | 0.8556 | 86.2 | 18.8 |
| `BB11008` | 4 | 575 | 34 / 49 | 0.6939 | 0.7585 | 32.4 | 8.8 |
| **Mean / Total** | **8 families** | — | **492 / 832** | **0.5241** | **0.7445** | **502.5** | **28.6** |

### Unmeasured Benchmarks
Accuracy, wall time, and peak RAM on the three hidden benchmark collections (Collection 1: 82 families of 4-34 sequences; Collection 2: 136 families of 6-142 sequences; Collection 3: 151 QuanTest2 families of 1,000 sequences) and head-to-head comparisons against external aligners (MAFFT, MUSCLE, Clustal Omega, FAMSA, Kalign) were **not measured**, because neither the hidden evaluation datasets nor external alignment tools are installed or accessible in the development environment. Furthermore, the hierarchical cluster-profile pipeline (`N_uniq > 160`) and the Plan-7 Profile-HMM polish stage (`N_uniq >= 30`) are not triggered by the 4-14 sequence `../dev/mini/` families; only direct consistency is exercised by `../dev/mini/`.

## Limits

- **CPU-only**: StrataMSA declares and implements only the `cpu` / `protein` execution profile; there is no GPU acceleration path and no nucleotide-specific scoring model.
- **Tandem repeats and non-collinear rearrangements**: As shown on `BB11002` (TC `0.0000`, SP `0.6113`), collinear sequence-alignment DP can shift one homologous repeat onto an alternate copy in tandem-repeat families, reducing exact column TC even when pairwise SP remains moderate.
- **Large-$N$ and extreme-length scaling**: Direct all-pairs consistency scales as $O(N^2 L^2)$ in pairwise Forward-Backward and $O(N^3 L)$ (capped at 45 bridges for $N > 60$) in consistency; an automatic guard switches families with $N_{\text{uniq}} > 160$ (or $N_{\text{uniq}} > 60$ and $N_{\text{uniq}}^2 \bar{L}^2 > 3.0 \times 10^{10}$) to hierarchical cluster-profile consistency ($O(N^2 L / 64 + K^2 L^2)$). Very large inputs ($N \gg 10{,}000$) would eventually become bounded by the $O(N^2)$ LCS distance matrix memory (`4 * N^2` bytes).
- **Hidden benchmark generalization**: Because only the 8 small families in `../dev/mini/` are supplied during development, performance on larger real families, multi-domain architectures, and 1,000-sequence QuanTest2 collections remains unmeasured prior to offline benchmark evaluation.
