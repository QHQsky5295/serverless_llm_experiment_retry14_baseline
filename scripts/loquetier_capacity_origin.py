"""Bind a relocated native view to an unchanged, independently measured capacity probe.

The original probe is never rewritten. Expensive equivalence checks are offline;
the serving path reads only two short manifests and their registered receipt.
"""
import ast
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data(path):
    return json.loads(Path(path).read_bytes())


def _same_native_metadata(old,new):
    locators={"source_view","source_adapter_sha256","helper_path","shared_package"}
    if old.keys()!=new.keys() or any(old[k]!=new[k] for k in old if k not in locators):
        raise ValueError("observed native sources, policy or timing changed")


def _reader_ast(path, extended):
    tree=ast.parse(Path(path).read_bytes())
    for name in ("qualified_http_population","load_http_replay_plan"):
        fn,=(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        branches=[s for s in fn.body if isinstance(s,ast.If) and ast.unparse(s.test)=="view == 'trace_w0_arrival_rate_v1'"]
        if len(branches)!=int(extended):raise ValueError("unexpected registered arrival-view branch count")
        for s in branches:fn.body.remove(s)
    return ast.dump(tree,include_attributes=False)


def attest(old_path,new_path,old_publisher,new_publisher,old_observer):
    old,new=data(old_path),data(new_path)
    _same_native_metadata(old,new)
    if (sha(old_publisher)!=old["source_adapter_sha256"] or sha(new_publisher)!=new["source_adapter_sha256"] or
            _reader_ast(old_publisher,False)!=_reader_ast(new_publisher,True)):
        raise ValueError("changes outside the two explicit workload-clock branches")
    packages=[Path(x["source_view"])/"loquetier_src" for x in (old,new)]
    # The archive's tc_measurement symlink is mutable; use its actual recorded
    # observer bytes. All other native Python files are compared, not just names.
    def files(root,observer,expected):
        values={p.relative_to(root).as_posix():sha(p) for p in root.rglob("*.py") if p.name!="tc_measurement.py"}
        if not values or sha(observer)!=expected:raise ValueError("native observer differs from its recorded hash")
        values["tc_measurement.py"]=sha(observer)
        return values
    src=files(packages[0],old_observer,old["helper_sha256"])
    dst=files(packages[1],packages[1]/"tc_measurement.py",new["helper_sha256"])
    if src!=dst:raise ValueError("native Python differs in the two views")
    return dict(schema="loquetier_capacity_source_equivalence_v1",original_manifest=str(old_path),
        original_manifest_sha256=sha(old_path),active_manifest_sha256=sha(new_path),
        historical_publisher_sha256=sha(old_publisher),active_publisher_sha256=sha(new_publisher),
        original_observer_sha256=sha(old_observer),native_python_sha256=dst,
        capacity_probe_repeated=False,capacity_measurements_modified=False)


def capacity_manifest_id(cfg):
    current=cfg["source_view_manifest_sha256"]
    origin=cfg.get("capacity_view_origin")
    if origin is None:return current
    if set(origin)!={"receipt","sha256"} or not Path(origin["receipt"]).is_absolute() or sha(origin["receipt"])!=origin["sha256"]:
        raise ValueError("unbound capacity equivalence receipt")
    ticket=data(origin["receipt"]);now=Path(cfg["source_view"])/"measurement_manifest.json"
    before=Path(ticket["original_manifest"])
    if (ticket["schema"]!="loquetier_capacity_source_equivalence_v1" or ticket["capacity_probe_repeated"] is not False or
            ticket["capacity_measurements_modified"] is not False or not ticket["native_python_sha256"] or
            sha(now)!=current or ticket["active_manifest_sha256"]!=current or sha(before)!=ticket["original_manifest_sha256"]):
        raise ValueError("original/current manifest binding differs")
    _same_native_metadata(data(before),data(now))
    return ticket["original_manifest_sha256"]
