# Scene network: dataset, training, evaluation

Builds `core/scene_net/scene_net.npz` (`core/scene_net/README.md`). Everything runs locally: clips and map
files never leave the machine and only the weights ship. No AEB label is read or written: the truth is
what ego and the others drove later.

```
python tools/scene_net/dataset.py <out>/tr --to 20261115
python tools/scene_net/dataset.py <out>/dev --holdout --limit 1000 --from 20261115 --to 20261206
python tools/scene_net/dataset.py <out>/fresh --holdout --skip 1000 --from 20261115 --to 20261206
python tools/scene_net/train.py train <out>/tr <model.pt> --d 256 --epochs 14 --bend 1.5
python tools/scene_net/evaluate.py <model.pt> <out>/dev --sweep
python tools/scene_net/evaluate.py <model.pt> <out>/fresh
python tools/scene_net/train.py export <model.pt> core/scene_net/scene_net.npz
```

17,853 training clips take about 23 minutes on 18 workers (5 GB), training about 10 minutes on a 16 GB card.
Choose settings on `dev` only and score a set nobody has looked at once.
`--skip` leaves out an earlier `--limit` only with the same `--from` and `--to`, which set the shuffle.

The app's shadow log (`core/scene_net/README.md`, Shadow log):

```
python tools/scene_net/shadow_report.py --since 2026-12-29T18:00
python tools/scene_net/shadow_replay.py <out>/shadow --from 20261115 --to 20261206 --skip 1000 --limit 240
python tools/scene_net/shadow_report.py <out>/shadow/*/scene_shadow.csv
```

The replay runs clips through the real scene and ACC threads with stub siblings: run it after any change to the
live path. 240 clips take about two minutes on 9 workers.

- **Map dropout:** half of every batch loses its map (`drop_map`), which must match a scene built with no route.
- **Left out of training:** a lead ego later steered round, or a lane change, with nothing to show for it yet.
  Those would teach that a stopped lead is no lead.
- **Holdout rows** carry what today's tracker says on the same frame, its failsafe apart.
- The first 0.5 s of a track is not scored: a replay's first frames read every speed as 0.
- Bend weighting of 3 in the loss bought nothing over 1; the bend term on the cut did.
