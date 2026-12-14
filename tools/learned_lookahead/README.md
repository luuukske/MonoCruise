# Learned lookahead: dataset and training

Builds `core/road_layout/scene_lookahead_model.npz`, the scene lookahead behind AEB's road path and
ACC's lookahead (`core/road_layout/README.md`, Scene lookahead and Learned lookahead for ACC).
Everything runs locally: clips and map files never leave the machine, and only the exported
weights ship. Contributed clips may be used because training stays local.

```
python tools/learned_lookahead/dataset.py <meta.json> <ds_dir> [workers]
LE_ARCH=scene LE_DROPOUT=0.1 LE_BS=2048 python tools/learned_lookahead/train.py train <ds_dir> <model.pt> holdout
python tools/learned_lookahead/train.py eval <ds_dir> <model.pt> - [out.json]
LE_ARCH=scene LE_DROPOUT=0.1 LE_BS=2048 python tools/learned_lookahead/train.py train <ds_dir> <model.pt> all
python tools/learned_lookahead/export.py export <model.pt> core/road_layout/scene_lookahead_model.npz
python tools/learned_lookahead/export.py check <model.pt> core/road_layout/scene_lookahead_model.npz <ds_dir>
```

`meta.json` lists clips as `{id, file, at, cls, ...}` with `file` relative to the clip store's parent.
Training needs torch (the CUDA build: about 2 minutes an epoch on a 16 GB card at `LE_BS=2048`;
the default 8192 overflows that card's memory and crawls). The app runs the exported weights in numpy.
The shipped model (iteration 4, 2026-12-13) is `LE_ARCH=scene`, dropout 0.1, K = 6, read back from
its checkpoint; its batch size was not recorded.

- **Subjects:** ego and every other moving vehicle in a clip, any speed and distance, with or without
  a map. Each one's own later path is the truth, so no labels are needed.
- **Excluded:** trucks over 120 km/h and cars over 150 km/h in the sample's window (reckless),
  reversing, and windows with a position or heading jump (TruckersMP catch-ups, teleports). Ego
  samples where ego leaves its lane for a slow vehicle ahead with no blinker, steering or drift
  are dropped from training: the model must not learn to steer around a lead nobody steered around yet.
- **Drive side:** each clip's drive side comes from which side oncoming lanes are on; training mirrors
  half of every batch left to right, drive side included, so continental drives teach UK roads too.
- **Target:** per distance (5 to 150 m), the true point minus the reference point (the map path,
  else the vehicle's own arc), K candidates with a probability each.
- **Held-out check:** `train ... holdout` keeps the latest 20 % of clips by date out (the shipped
  model's cut was 2026-11-14); `eval` compares it with ACC's fused path and the raw map path there,
  and with an older exported model when given one instead of `-`.

Inputs at runtime are built by `core/road_layout/scene_lookahead.py` exactly as `features.py` builds
them here: change one only together with the other and a retrain.
