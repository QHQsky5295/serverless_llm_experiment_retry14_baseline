"""Location may differ, but a capacity measurement cannot certify different native code."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from loquetier_capacity_origin import attest, capacity_manifest_id, sha


class CapacityManifestIdentity(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name)
        self.blank="def qualified_http_population(cfg):\n    view=cfg.get('view')\n    return False\n\ndef load_http_replay_plan(cfg):\n    view=cfg.get('view')\n    return None\n"
        self.origin,self.now=self.write("origin",self.blank),self.write("active",self.blank.replace(
            "    view=cfg.get('view')\n","    view=cfg.get('view')\n    if view == 'trace_w0_arrival_rate_v1':\n        return 1\n"))
        self.old=self.manifest("old",self.origin);self.new=self.manifest("new",self.now)
        self.observer=self.root/"old/loquetier_src/tc_measurement.py"

    def write(self,n,s):
        p=self.root/n;p.write_text(s);return p

    def manifest(self,n,reader):
        p=self.root/n;code=p/"loquetier_src";code.mkdir(parents=True)
        (code/"model.py").write_text("def forward():return 1")
        obs=code/"tc_measurement.py";obs.write_text("def sample():return 2")
        return self.write(n+"/measurement_manifest.json",json.dumps(dict(source_view=str(p),shared_package=n+"/pkg",
            helper_path=str(obs),helper_sha256=sha(obs),source_adapter_sha256=sha(reader),measured_sha256={"model.py":sha(code/"model.py")})))

    def ticket(self):
        return attest(self.old,self.new,self.origin,self.now,self.observer)

    def test_origin_preserved_for_relocation_only(self):
        ticket=self.ticket();t=self.write("ticket.json",json.dumps(ticket))
        cfg=dict(source_view=str(self.new.parent),source_view_manifest_sha256=sha(self.new))
        self.assertEqual(capacity_manifest_id(cfg),sha(self.new))
        cfg["capacity_view_origin"]=dict(receipt=str(t),sha256=sha(t))
        self.assertEqual(capacity_manifest_id(cfg),sha(self.old))
        with self.assertRaises(ValueError):capacity_manifest_id(dict(cfg,source_view_manifest_sha256="wrong"))

    def test_native_change_rejected(self):
        (self.new.parent/"loquetier_src/model.py").write_text("def forward():return 3")
        with self.assertRaises(ValueError):self.ticket()

    def test_nontiming_publisher_change_rejected_even_when_manifest_rehashed(self):
        self.now.write_text(self.now.read_text().replace("return False","return True"))
        m=json.loads(self.new.read_text());m["source_adapter_sha256"]=sha(self.now);self.new.write_text(json.dumps(m))
        with self.assertRaises(ValueError):self.ticket()


if __name__=="__main__":unittest.main()
