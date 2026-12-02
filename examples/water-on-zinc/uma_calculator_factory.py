"""OC25 ASE calculator for a locally staged FairChem UMA energy/force checkpoint."""
from importlib.metadata import version
from pathlib import Path

from packaging.version import Version


def make_uma_oc25_calculator(checkpoint, device="cuda", seed=241):
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    kwargs = {}
    if Version(version("fairchem-core")) >= Version("2.22"):
        from fairchem.core.units.mlip_unit.api.inference import inference_settings_default
        settings = inference_settings_default()
        settings.auto_add_default_untrained_tasks = False
        kwargs["inference_settings"] = settings
    model = load_predict_unit(str(Path(checkpoint).resolve()), device=device, seed=seed, **kwargs)
    return FAIRChemCalculator(model, task_name="oc25")
