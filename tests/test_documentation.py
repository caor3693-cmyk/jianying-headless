"""Check the handoff between examples without requiring the editor or native codecs."""
from pathlib import Path
import unittest


class DocumentationTests(unittest.TestCase):
    def test_documented_plan_handoff(self):
        import re
        refs = Path(__file__).resolve().parents[1] / 'skills/yichen-jianying-edit/references'
        plan = (refs / 'plan-format.md').read_text(encoding='utf-8')
        draft = (refs / 'headless-macos.md').read_text(encoding='utf-8')
        outputs = re.findall(r'edit_plan\.py compile\b[^\n]*?--out (\S+)', plan)
        inputs = re.findall(r'headless_draft\.py from-compiled\b[^\n]*?--compiled (\S+)', draft)
        self.assertTrue(outputs and inputs)
        for name in inputs:
            self.assertIn(name, [out.rstrip('/') + '/compiled.json' for out in outputs])



if __name__ == "__main__":
    unittest.main()
