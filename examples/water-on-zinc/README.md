# Water dissociation on stepped zinc

This application extends the random-interior-image acquisition example to a single adsorbed water on Zn84. The seven mobile band images correspond to VASP IMAGES=7. ASE counts nine geometries including the endpoints.

## Analysis

Run `python plot_history.py previous_metrics.csv figures` with Matplotlib and NumPy. The expected columns are iteration, surrogate_neb_fmax_eV_per_A, force_mae_eV_per_A and surrogate_neb_barrier_eV. Each force error in the source row belongs to the preceding checkpoint predicting a newly acquired DFT frame. The plot aligns it to that model.

## Band and independent audit

Run `python water_band.py band MODEL.pt endpoints.traj output_directory --factory module:function` inside a GPU allocation with ASE, NumPy and the UMA runtime installed. The factory accepts checkpoint path, device and seed and returns an ASE calculator for the OC25 task. The inputs require preserved atom order, OC tags, original FixAtoms bottom-Zn mask, and the two original endpoint structures.

IDPP initializes seven moving images. FIRE relaxes the ordinary band below 0.20 eV/Å, resets its momentum, then relaxes the climbing band below 0.020 eV/Å. The spring constant is 0.5 eV/Å² and maximum step is 0.03 Å. Each stage has a 1,000-step cap. The smallest projected force in the climbing stage selects the saved band. A restarted optimizer resumes the saved coordinates with reset momentum.

Run `python water_band.py audit MODEL.pt labeled_path.traj errors.csv --factory module:function` on electronic energies and forces from VASP at identical geometries. Summarize interior frames separately when endpoints were training inputs. Use the same DFT energy convention for the reference and model comparison.

## Training and DFT orchestration

`experiment.py` is the site adapter for the established zinc campaign. It depends on the project-specific FairChem training scripts, VASP preparation, collection and Slurm launcher in the site's `scripts/` directory, and the historical label archive. Set WATER_WORK to an isolated writable project, WATER_HISTORY to its reference archive, WATER_INFERENCE to the validated inference interpreter, and BAX_ACQUIRED_DIR to a writable directory within WATER_WORK. Set BAX_INITIAL_DFT_FRAMES=endpoints and BOTTOM_ZINC_LAYERS=2. The licensed VASP binary/potentials and private training inputs are provided by the site.

The baseline mode independently labels all nine original UMA geometries and scores both models. The continuation mode trains on the original two DFT endpoints, 28 previous acquisitions, and one additional random interior image per completed round. Each round starts fine-tuning from the original UMA weights. The previous model predicts the next frame before it enters training. The legacy combined absolute error gives one energy residual and each mobile force component equal numerical weight. Its mixed-unit value is recorded separately from the force MAE. Two consecutive rounds below 0.1 on that metric and 0.020 eV/Å on the projected maximum force trigger a full-path DFT check. Active-learning labels and independent full-path checks are stored separately. The code records stage wall times and Slurm IDs for resource accounting.

To compare two sets of predictions on the same frames, run `python plot_audit.py original.csv fine_tuned.csv paired`. This saves the paired energy profiles, per-image mobile force errors, and interior-only summary metrics. The bundled default factory accepts a locally available UMA checkpoint. On Perlmutter, the continuation can use a new dependent allocation at a round boundary when less than 90 minutes remain; set WATER_CONTINUATION_LAUNCHER to a site Slurm script that accepts the continuation argument to enable this on another cluster.
