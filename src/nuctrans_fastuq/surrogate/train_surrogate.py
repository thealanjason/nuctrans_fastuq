"""
Trains a surrogate on the model box's output, validates it right away, and
saves it together with its validation metrics.

    python -m nuctrans_fastuq.surrogate.train_surrogate --config config.yaml --scenario_name Case3_Claystone \
        --uncertain_parameters uncertain_parameters.yaml \
        --training_data train.h5 --validation_data val.h5 \
        --scenario_folder . --engine_folder surrogate_models/engine_pce_3f9a1c2e

config.yaml is the surrogate block of the scenario yaml (with the defaults
applied). All locations are passed in; nothing is looked up by folder layout.
"""
import argparse
import sys
from pathlib import Path

from .experiment import Experiment
from .runner import train_surrogate


def parse_args():
    parser = argparse.ArgumentParser(description="Train and validate a surrogate.")
    parser.add_argument("--config", required=True, help="yaml with the surrogate settings.")
    parser.add_argument("--scenario_name", required=True)
    parser.add_argument("--uncertain_parameters", required=True,
                        help="yaml with the uncertain_parameters block.")
    parser.add_argument("--training_data", required=True, help="Training model results (.h5).")
    parser.add_argument("--validation_data", default=None, help="Validation model results (.h5).")
    parser.add_argument("--scenario_folder", required=True,
                        help="Folder holding rock_data/, geometry/ and nuclide_water_diffusivity_data/.")
    parser.add_argument("--engine_folder", required=True,
                        help="Folder the engine, manifest and metrics are written to.")
    return parser.parse_args()


def main():
    args = parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        surrogate_cfg = yaml.safe_load(f)

    exp = Experiment(
        name=args.scenario_name,
        path=Path(args.config),
        raw={
            "scenario": args.scenario_name,
            "training_data": str(Path(args.training_data).resolve()),
            "validation_data": (str(Path(args.validation_data).resolve())
                                if args.validation_data else None),
            "surrogate": surrogate_cfg,
        },
        parameters_file=Path(args.uncertain_parameters),
        scenario_folder=Path(args.scenario_folder),
        engine_folder=Path(args.engine_folder),
    )
    print(exp.describe())
    exp.require_training_data()

    engine = train_surrogate(
        meta_model_opts=exp.build_meta_model_opts(),
        exp_design_opts=None,
        n_init=exp.n_init,
        parameters_path=exp.parameters_path,
        scenario_dir=exp.scenario_dir,
        config_path=exp.config_path,
        training_path=exp.training_path,
        validation_path=exp.validation_path,
        output_qoi=exp.output_qoi,
        z_interest=exp.z_interest,
        t_interest=exp.t_interest,
        seed=exp.seed,
        transform=exp.surrogate.get("transform"),
        qoi=exp.qoi,
        z_range=exp.z_range,
        z_min_variance=exp.z_min_variance,
        engine_path=exp.engine_path,
        scenario=exp.scenario,
        engine_settings=exp.surrogate_specs(),
        validation=exp.validation,
        verbose=True,
    )

    # Only now that engine.h5 exists do we write its manifest
    exp.write_manifest(exp.engine_path, stage="surrogate", extra={
        "kind": "engine",
        "scenario": exp.scenario,
        "engine_name": exp.engine_path.parent.name,
        "run_name": exp.run_name,
        "output_qoi": exp.output_qoi,
        "type": exp.surrogate_type,
        "specs": exp.surrogate_specs(),
        "n_nodes": (exp.n_nodes if exp.n_nodes is not None else len(engine.out_names)),
        "z_resolved": list(engine.out_names),
        "qoi": exp.qoi,
        "validation": exp.validation,
        "z_interest": exp.z_interest,
        "t_interest": exp.t_interest,
        "n_init": exp.n_init,
        # file names only; both files live in <hash8>/model_results/
        "trained_on": exp.training_path.name,
        "validated_on": (exp.validation_path.name
                         if exp.validation_path is not None else None),
    })
    print(f"\nSurrogate saved -> {exp.engine_path}")


if __name__ == "__main__":
    main()
