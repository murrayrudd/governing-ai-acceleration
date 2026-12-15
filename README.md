# Governing AI acceleration under deep uncertainty

**Murray A. Rudd · Futures Insight Research Ltd. · Model 0.1.0 · 2026-12-15**

How long can a laboratory wait for evidence and still act on what it learns? A restriction on researchers’ access to a new AI model can give reviewers more time to correct deficiencies. It can also delay the development of a useful application. The model compares 32 arrangements for governing research access and identifies when two actors who value those consequences differently would both accept an arrangement.

**Working paper DOI** — pending. This repository contains the model and replication materials. The working paper is under development.

## Explore the results

Download [explore.html](https://raw.githubusercontent.com/murrayrudd/governing-ai-acceleration/main/explore.html) and open the saved file in a browser. It works offline. The [source file](explore.html) contains all the data for its controls.

- Move the effective date of a restriction in the 248-day assessment. Compare the last day on which the reviewers could finish in time with the first day on which both actors would accept the consequences.
- Switch to the 345-day assessment and compare days 200, 201, and 205. The timing of final approval can leave a gap between two intervals of acceptable dates.
- In the comparison of 32 arrangements, switch between low and high costs of delay. With the reference settings for other controls, immediate research access with extra reviewers meets both actors’ requirements in the same proportion of cases. Its position changes as the alternatives become more costly.

The explorer displays precomputed results. The full analysis evaluates 7,968 instructions across 64 combinations of assumptions. Joint coverage measures how often both actors’ loss limits are met in the same simulated history. It cannot establish public support, realized welfare, or the probability of a particular technological future.

## Reproduce the model

Use Python 3.12 in a fresh environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -B reproduce.py output
```

Choose a new output directory for each run. The program rebuilds both technology families from the 18 observations, reconstructs the assessment contexts, selects rules on discovery, and evaluates them on the check sample. It uses four worker processes by default. Use `--workers 1` on a smaller machine. The calculations require no network connection after installation.

The run writes 59 data files and the selection record in `output/results/`, nine illustrations in PNG and PDF in `output/figures/`, and an offline explorer in `output/explore.html`. The output folder is excluded from version control.

The run checks the selected instructions, timing calculations, paired comparisons, 327 numerical benchmarks, and 12 reference tables. It also compares the 59 data files against [reference hashes](reference/output_hashes.sha256). Numerical libraries and compression can produce different file bytes on different platforms. Add `--strict` to require byte agreement. The selection record includes hashes of local source files and is checked separately. Keep assertions enabled.

To repeat the numerical tests on an existing run and optionally test the explorer with Node.js, run

```sh
python -B model/check_outputs.py output
node check_reader.js output
```

## Model and data

| Research question | Model files | Reference data |
| --- | --- | --- |
| How is technological progress represented? | [Trajectory fitting](model/baseline/technology.py) and [research access](model/release.py) | [Index observations](model/baseline/engine/frontier.csv) and [matched paths](reference/paired_technology.csv) |
| When does an opportunity expire? | [Effective dates](model/windows.py) and [attainability](model/alternatives.py) | [Joint feasibility](reference/feasibility_totals.csv) and [signal accuracy](reference/signal_accuracy.csv) |
| Which changes meet both actors’ requirements? | [Joint evaluation](model/linked.py) and [causal assumptions](model/response.py) | [Alternative beliefs](reference/beliefs.csv) and [identical classifications](reference/same_cases.csv) |
| What changes when the board has more options? | [Service targets](model/targets.py) and [selection](model/select_rules.py) | [Policy menu](reference/menu_aspirations.csv), [selection](reference/decisions.json), and [mixtures](reference/mixtures.csv) |

The [experimental design](model/PROTOCOL.md) describes the assumptions, decision rules, and scope of inference. The 32,768 discovery cases and 16,384 check cases share technological paths within each sample. The two groups of cases were used previously for timing research. The extensions are exploratory.

The historical observations were digitized from Figure 1 of Jones, Hermle, Jones, Korinek, Tonetti, and McCrory (2026), [Recursive Self-Improvement and the Pace of AI Progress](https://www.anthropic.com/research/working-papers/2026-04). The [optional marker check](model/baseline/engine/read_markers.py) requires the original PDF and PyMuPDF. The reference grid approximates the authors’ benchmark. The review calendars, institutional arrangements, loss weights, and service assumptions are simulated.

## Citation and rights

Rudd, M. A. (2026). *Governing AI acceleration under deep uncertainty* (version 0.1.0) [Computer software]. Futures Insight Research Ltd. Please identify the commit used in any replication.

[Machine-readable citation](CITATION.cff) · [MIT License](LICENSE.md) for the original software and its documentation. Third-party material retains its original terms.

Murray A. Rudd · [ORCID](https://orcid.org/0000-0001-9533-5070) · [SSRN](https://papers.ssrn.com/sol3/cf_dev/AbsByAuth.cfm?per_id=5958022) · [Google Scholar](https://scholar.google.co.uk/citations?hl=en&user=84qbofEAAAAJ)
