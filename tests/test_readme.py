from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_readme_quick_start_matches_the_example():
    script = (ROOT / "examples" / "quickstart.py").read_text()
    assert f"```python\n{script}```" in (ROOT / "README.md").read_text()
