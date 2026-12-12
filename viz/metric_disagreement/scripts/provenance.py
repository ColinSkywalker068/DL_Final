"""Link figures and key numbers to a compact, file-level raw source manifest."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis_common import MANIFEST_FIELDS, ROOT, checkpoints, csv_write, value
from key_numbers import KEY_CSV, METRICS_CSV, SOURCE_CSV, Tables
from sources import source_members
from stage3_common import FIGURE_NAMES, G_RUNS, REGRET_COHORTS, REGRET_CSV

MANIFEST_CSV = "source_manifest.csv"
KEY_SOURCES_CSV = "data/key_number_sources.csv"
FULL_MANIFEST = "data/source_manifest_full.csv.gz"
FIGURE_SOURCES = "figures/SOURCES.md"
ARCHIVE_LIMIT = 3_000_000

FIGURE_INPUTS = (
    (METRICS_CSV,),
    (METRICS_CSV,),
    (METRICS_CSV, "correlations.csv"),
    (METRICS_CSV, "correlations.csv"),
    (METRICS_CSV, "correlations.csv"),
    (METRICS_CSV,),
    (METRICS_CSV,),
    (METRICS_CSV,),
    (METRICS_CSV,),
    (METRICS_CSV, SOURCE_CSV),
    (METRICS_CSV, SOURCE_CSV, "data/source_correlations.csv"),
    (METRICS_CSV, "data/runs.csv", REGRET_CSV),
)
CHECKPOINT_LOOKUP = "Join (run, level, update) to manifest membership; use host and source path to identify the raw file."
COHORT_LOOKUP = "Expand the named cohort from all_metrics.csv and data/runs.csv using analysis_common.cohorts. "
SOURCE_LOOKUP = "Join source to manifest path, and run + update to the frozen_dev validation row. "
LOOKUPS = {
    METRICS_CSV: "Resolve the selector in all_metrics.csv (expand named cohorts before filtering). " + CHECKPOINT_LOOKUP,
    SOURCE_CSV: SOURCE_LOOKUP,
    "data/source_correlations.csv": "Expand selected rows using sources.source_members in source_decomposition.csv. " + SOURCE_LOOKUP,
    "data/twins_counts.csv": "Use the frozen_healthy cohort for both twin searches. " + COHORT_LOOKUP + CHECKPOINT_LOOKUP,
    "counterexamples.csv": "Use x_run + x_update and y_run + y_update at in_run_val. " + CHECKPOINT_LOOKUP,
    "data/within_run.csv": "Expand selected runs or method families to their in_run_val checkpoints. " + CHECKPOINT_LOOKUP,
    "correlations.csv": COHORT_LOOKUP + CHECKPOINT_LOOKUP,
    "data/concordance.csv": COHORT_LOOKUP + CHECKPOINT_LOOKUP,
    "data/counterexample_counts.csv": COHORT_LOOKUP + CHECKPOINT_LOOKUP,
    REGRET_CSV: COHORT_LOOKUP + CHECKPOINT_LOOKUP,
}


def lookup_selector(query):
    """Remove calculations that do not change the source records selected."""
    if query.get("op") == "ratio":
        return {"sides": [lookup_selector(side) for side in query["sides"]]}
    if query.get("op") == "run_count_searched":
        return query
    return {key: query[key] for key in ("cohort", "method", "where") if key in query}


def key_prefix(id_):
    for prefix in ("vicreg_over_sigreg_", "selection_regret_", "all_improve_mse_worsens_", "h_source_"):
        if id_.startswith(prefix):
            return prefix
    return id_.split("_", 1)[0] + "_"


class Lineage:
    def __init__(self, tables):
        self.tables = tables
        self.manifest = [{field: r[field] for field in MANIFEST_FIELDS} for r in tables.read(MANIFEST_CSV)]
        self.files = {}
        self.by_run_level = defaultdict(list)
        for i, row in enumerate(self.manifest):
            self.files[row["path"]] = i
            for run in row["run"].split("|"):
                for level in row["level"].split("|"):
                    self.by_run_level[run, level].append(i)
        self.packed = checkpoints(tables.read(METRICS_CSV))
        self.frozen = {r["run"]: r for r in tables.groups()["frozen_all"]}

    @lru_cache(maxsize=None)
    def checkpoint(self, run, level, update):
        indices = frozenset(i for i in self.by_run_level[run, level]
                            if update in self.manifest[i]["update"].split("|"))
        assert indices, (run, level, update)
        return indices

    def checkpoints(self, rows):
        result = set()
        for r in rows:
            indices = self.checkpoint(r["run"], r["level"], r["update"])
            if r.get("source"):
                documented = r["level"] == "documented"
                source = r["source"].partition(":")[0] if documented else r["source"]
                record = self.files[source]
                host = "local" if documented else r["host"]
                assert record in indices and host == self.manifest[record]["host"], r["source"]
            result.update(indices)
        return result

    def sources(self, rows):
        for r in rows:
            frozen = self.frozen[r["run"]]
            origin = self.manifest[self.files[r["source"]]]
            assert frozen["update"] == r["update"] == origin["update"] and r["run"] == origin["run"], r["source"]
        return (self.checkpoints(self.frozen[r["run"]] for r in rows)
                | {self.files[r["source"]] for r in rows})

    def figure_rows(self, name):
        rows = self.tables.read(f"figures/data/{name}.csv")
        if name == "E_metric_agreement":
            return self.tables.groups()["frozen_healthy"]
        if name == "H_metric_twins":
            return [{key: r[f"{side}_{key}"] for key in ("run", "level", "update", "host")}
                    for r in rows for side in ("without", "with")]
        if name == "I_selection_regret":
            return [r for cohort in REGRET_COHORTS for r in self.tables.groups()[cohort]]
        if name == "F_ranking_reversal":
            return [*rows, self.frozen[G_RUNS[1][1]]]
        return rows

    def figure(self, name):
        rows = self.figure_rows(name)
        indices = self.checkpoints(rows)
        for field in ("hscd_file", "fingerprint_file"):
            if field in rows[0]:
                source_keys = {(r["run"], r["update"], r[field]) for r in rows}
                sources = [r for r in self.tables.read(SOURCE_CSV)
                           if (r["run"], r["update"], r["source"]) in source_keys]
                assert {(r["run"], r["update"], r["source"]) for r in sources} == source_keys, name
                indices.update(self.sources(sources))
        return indices

    def number(self, path, selected):
        if path == METRICS_CSV:
            return self.checkpoints(selected)
        if path == SOURCE_CSV:
            return self.sources(selected)
        if path == "data/source_correlations.csv":
            source = self.tables.read(SOURCE_CSV)
            return self.sources([member for r in selected for member in source_members(source, r)])
        if path == "data/twins_counts.csv":
            return self.checkpoints(self.tables.groups()["frozen_healthy"])
        if path == "counterexamples.csv":
            return {i for r in selected for side in ("x", "y")
                    for i in self.checkpoint(r[f"{side}_run"], "in_run_val", r[f"{side}_update"])}
        if path == "data/within_run.csv":
            runs = {r["run"] for r in selected if r["scope"] == "run"}
            families = {r["method_family"] for r in selected if r["scope"] == "family_summary"}
            return self.checkpoints(r for run, group in self.packed.items()
                                    if run in runs or group[0]["method_family"] in families for r in group)
        assert path in ("correlations.csv", "data/concordance.csv", "data/counterexample_counts.csv", REGRET_CSV), path
        return self.checkpoints(r for s in selected for r in self.tables.groups()[s["cohort"]])

    def links(self):
        figure_links = defaultdict(set)
        for name in FIGURE_NAMES:
            indices = self.figure(name)
            assert indices, name
            for i in indices:
                figure_links[i].add(f"figures/data/{name}.csv")

        key_links, index = defaultdict(set), {}
        for entry in self.tables.read(KEY_CSV):
            source = entry["source_file"]
            query = json.loads(entry["row_selector"])
            result, rows = self.tables.derive(source, query, entry["column"])
            assert entry["value"] == ("" if result is None else str(result)), entry
            indices = self.number(source, rows)
            assert indices, entry
            prefix = key_prefix(entry["id"])
            selector = json.dumps(lookup_selector(query), sort_keys=True, separators=(",", ":"))
            ids, previous = index.setdefault((prefix, source, selector), (set(), indices))
            assert previous == indices, (prefix, source, selector)
            ids.add(entry["id"])

        groups = []
        for (prefix, source, selector), (ids, indices) in sorted(index.items()):
            groups.append(dict(key_number_prefix=prefix, source_file=source, selector=selector,
                               n_key_numbers=len(ids), n_raw_records=len(indices), lookup=LOOKUPS[source]))
            for i in indices:
                key_links[i].update(ids)
        return figure_links, key_links, groups

    def full_rows(self, figure_links, key_links):
        return [dict(row, figure_csvs="|".join(sorted(figure_links.get(i, ()))),
                     key_number_ids="|".join(sorted(key_links.get(i, ()))))
                for i, row in enumerate(self.manifest)]

    def figure_sources(self):
        chunks = [
            "# E1 figure sources\n\n",
            "Each figure links to its plotted CSV and the tables used to make it. For raw files, match "
            "the selected rows by run, level and update in [source_manifest.csv](../source_manifest.csv). "
            "Pipe-delimited manifest fields indicate that one file serves multiple runs, levels or updates. "
            "For source decomposition, match the reported source path as well. "
            "The [key-number index](../data/key_number_sources.csv) gives selectors and raw-record counts.\n",
        ]
        for name, inputs in zip(FIGURE_NAMES, FIGURE_INPUTS, strict=True):
            rows = self.figure_rows(name)
            runs = sorted({r["run"] for r in rows})
            refs = ", ".join(f"[{path}](../{path})" for path in inputs)
            if name == "I_selection_regret":
                listing = (f"{len(runs)} runs in " + " and ".join(
                    f"`{cohort}` (n = {len(self.tables.groups()[cohort])})" for cohort in REGRET_COHORTS)
                    + ". Use these cohorts for all candidates. The plotted CSV gives the picked and best runs.")
            elif name == "E_metric_agreement":
                listing = f"{len(runs)} runs in `frozen_healthy`. Use the d=64 frozen validation rows without scale collapse."
            elif len(runs) > 12:
                listing = f"{len(runs)} runs identified by the `run` column in the plotted CSV."
            else:
                listing = ", ".join(f"`{run}`" for run in runs) + "."
            chunks.append(f"\n## {name}\n\n[Plotted CSV](data/{name}.csv) · {refs}\n\n{listing}\n")
        return "".join(chunks)


def main():
    lineage = Lineage(Tables())
    figures, keys, groups = lineage.links()
    csv_write(MANIFEST_CSV, lineage.manifest, MANIFEST_FIELDS)
    csv_write(KEY_SOURCES_CSV, groups)
    (ROOT / FIGURE_SOURCES).write_text(lineage.figure_sources(), encoding="utf-8")
    archive = ROOT / FULL_MANIFEST
    with TemporaryDirectory(dir=archive.parent) as tmp:
        candidate = Path(tmp) / archive.name
        csv_write(candidate, lineage.full_rows(figures, keys), (*MANIFEST_FIELDS, "figure_csvs", "key_number_ids"))
        archive_size = candidate.stat().st_size
        if archive_size <= ARCHIVE_LIMIT:
            candidate.replace(archive)
        else:
            archive.unlink(missing_ok=True)
    print(f"Provenance: {len(lineage.manifest)} raw records, {(ROOT / MANIFEST_CSV).stat().st_size:,} bytes;"
          f" {len(groups)} key-number selectors; full gzip {archive_size:,} bytes"
          f" ({'retained' if archive.is_file() else 'over limit'})")


if __name__ == "__main__":
    main()
