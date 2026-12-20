from pathlib import Path
import json, sys
import numpy as np
import torch
from physics_jepa.v1.data import FRAMES
from physics_jepa.v2_1.data import Pack, PackedSplit
from physics_jepa.v2_1.d4 import D4Clips
from physics_jepa.v2_1.hierarchy import _encode_views, _parameter_group, analyze, sample_plan
from physics_jepa.v2_1.panel import _load_checkpoint_encoder, _check_pack_normalization

class Reader:
    def __init__(self, pack, starts):
        self.frames = pack.memmap("train")
        self.stats = pack.stats
        self.starts = starts
        self.index = None

    def clips(self, rows):
        result = None
        for index in np.unique(rows[:,0]):
            if self.index != index:
                self.index = index
                windows = np.concatenate([self.frames[index, start:start+FRAMES] for start in self.starts])
                packed = PackedSplit.from_tensor(torch.from_numpy(windows[None]))
                self.reader = D4Clips(packed, self.stats)
                if index % 25 == 0:
                    print(f"Streaming train trajectory {index+1}/{len(self.frames)}.", flush=True)
            mask = rows[:,0] == index
            local = rows[mask].copy()
            local[:,0] = 0
            local[:,1] = np.searchsorted(self.starts, local[:,1]) * FRAMES
            batch = self.reader.clips(local)
            if result is None:
                result = torch.empty((len(rows), *batch.shape[1:]), dtype=batch.dtype)
            result[mask] = batch
        return result

def main():
    root, work = map(Path, sys.argv[1:3])
    torch.set_num_threads(4)
    device = torch.device("cpu")
    pack = Pack(work/"data/active_matter_v2_1_pack")
    inputs = json.loads((root/"runs.json").read_text())
    extra = "--other-seeds" in sys.argv[3:]
    paths = [Path(x["checkpoint"]) for x in inputs[1:]] if extra else [
        work/"checkpoints/active_matter_v2_1/ood-v63-full-s137/best-encoder.pth",
        Path(inputs[0]["checkpoint"]),
    ]
    labels = ("V7 seed 42", "V7 seed 1") if extra else ("V6.3", "V7")
    models = []
    for path in paths:
        with path.open("rb") as f:
            encoder, stats, bf16, _, update = _load_checkpoint_encoder(f,device)
        _check_pack_normalization(pack, stats)
        assert not bf16 and update == 3000
        models.append(encoder)
    names = pack.meta["splits"]["train"]["trajectories"]
    groups = np.unique(np.array([_parameter_group(shard) for shard,_ in names]),axis=0,return_inverse=True)[1]
    all_rows, _ = sample_plan(np.arange(len(names)))
    starts = [9,27,46,64]
    rows = all_rows[:,starts]
    def encode_both(clips):
        return torch.cat([encoder(clips) for encoder in models],dim=-1)
    cache = root/("cpu_other_seeds_blocks" if extra else "cpu_subset_blocks")
    cache.mkdir(exist_ok=True)
    blocks = []
    reader = Reader(pack, starts)
    for start in range(0, len(rows), 25):
        block_rows = rows[start:start+25]
        path = cache/f"paired-{start:03d}.npy"
        if not path.exists():
            block = _encode_views(encode_both, reader, block_rows, False, 4)
            stage = path.with_suffix(".tmp")
            with stage.open("wb") as f:
                np.save(f, block, allow_pickle=False)
            stage.replace(path)
        block = np.load(path, allow_pickle=False)
        assert block.shape == (len(block_rows), len(starts), 4, 128)
        blocks.append(block)
    latents = np.concatenate(blocks)
    reports = {name:analyze(values,groups)["raw"]["balanced"] for name,values in
               zip(labels,np.split(latents, 2, axis=-1), strict=True)}
    output = {"starts":starts,"trajectories":len(names),"views":4,"device":"CPU FP32","split":"train",
              "note":"Reduced panel for GPU provisioning fallback. Uses the same starts and views on both encoders.",
              "runs":reports}
    destination = root/("cpu_other_seeds.json" if extra else "cpu_subset.json")
    stage = destination.with_suffix(".tmp")
    stage.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    stage.replace(destination)
    for name, report in reports.items():
        print(name, report["cross_view"]["traces"], report["cross_view"]["fractions"])
if __name__ == "__main__":
    main()

