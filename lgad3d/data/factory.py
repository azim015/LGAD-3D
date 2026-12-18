"""Dataset selection: Version 1 (nuScenes) or Version 2 (Waymo).

Both versions emit the same batch contract, so everything downstream -- model,
losses, trainer, evaluator -- is shared.  A config selects the version with
`dataset: nuscenes | waymo`; omitting it keeps Version 1, so no existing config
changes behaviour.
"""

from __future__ import annotations


def build_dataset(data_cfg: dict, split: str, dataset: str = "nuscenes"):
    """-> (dataset, sensor_info) where sensor_info carries the beam table and
    ring count the model needs for that sensor."""
    d = dict(data_cfg)
    if dataset == "waymo":
        from .waymo_dataset import WaymoBins, WaymoDataCfg

        ds = WaymoBins(WaymoDataCfg(**d, split=split))
        return ds, {"n_rings": ds.cfg.n_rings,
                    "beam_elev_deg": tuple(ds.beam_inclinations_deg),
                    "rear_gap_deg": ds.rear_gap_deg}
    if dataset != "nuscenes":
        raise ValueError(f"unknown dataset {dataset!r}; expected nuscenes or waymo")

    from .nuscenes_dataset import DataCfg, NuScenesBins

    ds = NuScenesBins(DataCfg(**d, split=split))
    return ds, {"n_rings": ds.cfg.n_rings,
                "beam_elev_deg": (tuple(ds.cfg.beam_elev_deg)
                                  if ds.cfg.beam_elev_deg is not None else None),
                "rear_gap_deg": 0.0}
