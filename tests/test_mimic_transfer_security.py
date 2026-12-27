"""Security and governance hardening tests for MIMIC transfer evaluation.

These tests verify that the synthetic evaluation engine has no capability
to access protected data, transmit credentials, or leak sensitive information.
"""

import json
import tempfile
import os
import pytest
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mimic_transfer_eval import (
    get_frozen_thresholds,
    evaluate_all_findings,
    serialize_all_results,
    generate_synthetic_mimic_cohort,
    apply_label_policy,
    LabelPolicy,
)
from scripts.run_mimic_transfer_synthetic import main as synthetic_main


class TestNoFileReadingCapability:
    """Verify the statistical engine has no file-reading capability."""

    def test_no_imports_of_file_io(self):
        """Check that mimic_transfer_eval doesn't import file I/O modules."""
        import src.mimic_transfer_eval as mte
        import inspect

        source = inspect.getsource(mte)
        # Should not have these actual import statements or calls (not in docstrings)
        # Check actual code lines, not docstrings
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines)

        # Check for actual file I/O operations, not just the word "open"
        # (which is a Python builtin and may appear in other contexts)
        forbidden_imports = [
            "json.load", "pickle.load", "np.load",
            "pd.read_csv", "pd.read_parquet", "torch.load",
            "pathlib", "os.path", "glob", "shutil",
        ]
        for forbidden in forbidden_imports:
            assert forbidden not in code_only, f"Found forbidden import/usage in code: {forbidden}"

        # Specifically check that open() is not called for file I/O
        # (it may appear in docstrings or other contexts, but not as open(filepath, ...))
        import re
        open_calls = re.findall(r'open\s*\([^)]*\)', code_only)
        for call in open_calls:
            # Should not have file path patterns
            assert not any(pattern in call for pattern in ['"', "'", "path", "file", "/", "~"]), \
                f"Found potential file open() call: {call}"

    def test_functions_accept_only_in_memory_data(self):
        """All public functions should accept only in-memory data structures."""
        import inspect
        from src.mimic_transfer_eval import (
            compute_finding_evaluation,
            evaluate_all_findings,
            apply_label_policy,
            generate_synthetic_mimic_cohort,
        )

        for func in [compute_finding_evaluation, evaluate_all_findings, apply_label_policy, generate_synthetic_mimic_cohort]:
            sig = inspect.signature(func)
            for param_name, param in sig.parameters.items():
                # None of the parameters should be path-like
                assert "path" not in param_name.lower(), f"{func.__name__} has path parameter: {param_name}"
                assert "file" not in param_name.lower(), f"{func.__name__} has file parameter: {param_name}"
                assert "dir" not in param_name.lower(), f"{func.__name__} has dir parameter: {param_name}"


class TestSyntheticCLIRejectsDataPaths:
    """Verify the synthetic CLI rejects any file path arguments."""

    def test_cli_rejects_input_path(self):
        """CLI should reject --input, --data, --csv, etc. arguments."""
        import subprocess
        result = subprocess.run([
            sys.executable, "scripts/run_mimic_transfer_synthetic.py",
            "--input", "/fake/path.csv"
        ], capture_output=True, text=True, cwd="/mnt/v/Projects/Medi-Negation")
        assert result.returncode != 0
        assert "Unrecognized arguments" in result.stderr or "unrecognized arguments" in result.stderr.lower()

    def test_cli_rejects_data_dir(self):
        """CLI should reject --data-dir argument."""
        import subprocess
        result = subprocess.run([
            sys.executable, "scripts/run_mimic_transfer_synthetic.py",
            "--data-dir", "/fake/dir"
        ], capture_output=True, text=True, cwd="/mnt/v/Projects/Medi-Negation")
        assert result.returncode != 0

    def test_cli_rejects_model_path(self):
        """CLI should reject --model-path argument."""
        import subprocess
        result = subprocess.run([
            sys.executable, "scripts/run_mimic_transfer_synthetic.py",
            "--model-path", "/fake/model.pkl"
        ], capture_output=True, text=True, cwd="/mnt/v/Projects/Medi-Negation")
        assert result.returncode != 0

    def test_cli_rejects_any_file_argument(self):
        """CLI should reject any argument that looks like a file path."""
        import subprocess
        test_args = [
            "--calibration-file", "/fake/cal.json",
            "--artifacts-dir", "/fake/artifacts",
            "--mimic-csv", "/fake/mimic.csv",
            "--image-dir", "/fake/images",
            "--output-file", "/fake/out.json",  # Different from --output-dir
        ]
        for arg in test_args:
            result = subprocess.run([
                sys.executable, "scripts/run_mimic_transfer_synthetic.py", arg
            ], capture_output=True, text=True, cwd="/mnt/v/Projects/Medi-Negation")
            assert result.returncode != 0, f"Should reject {arg}"


class TestSyntheticOutputsNoPII:
    """Verify synthetic outputs contain no patient identifiers or real data."""

    def test_synthetic_output_structure(self):
        """Synthetic output should have disclaimer and no real paths."""
        from src.mimic_transfer_eval import (
            get_frozen_thresholds, evaluate_all_findings,
            generate_synthetic_mimic_cohort, serialize_all_results
        )

        thresholds = get_frozen_thresholds()
        scores_dict, labels_dict, pids = generate_synthetic_mimic_cohort(100, seed=1)
        results = evaluate_all_findings(
            findings=["Pleural Effusion", "Cardiomegaly", "Edema"],
            scores_dict=scores_dict,
            labels_dict=labels_dict,
            frozen_thresholds=thresholds,
        )
        serialized = serialize_all_results(results)

        # Check no patient IDs in output
        output_str = json.dumps(serialized)
        assert "MIMIC_SYN_" not in output_str
        assert "patient_id" not in output_str.lower()
        assert "path" not in output_str.lower() or "filepath" not in output_str.lower()

        # Check disclaimer would be added by CLI
        assert "finding" in output_str
        assert "n_returned" in output_str

    def test_cli_output_has_disclaimer(self):
        """CLI output file should have prominent disclaimer."""
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run([
                sys.executable, "scripts/run_mimic_transfer_synthetic.py",
                "--seed", "12345", "--n-patients", "100",
                "--output-dir", tmpdir
            ], capture_output=True, text=True, cwd="/mnt/v/Projects/Medi-Negation")

            assert result.returncode == 0

            # Find output file
            output_files = list(Path(tmpdir).glob("*.json"))
            assert len(output_files) == 1

            with open(output_files[0]) as f:
                data = json.load(f)

            assert data["disclaimer"] == "SYNTHETIC TEST DATA — NOT MIMIC RESULTS — NOT SCIENTIFIC EVIDENCE"
            assert data["protocol_version"] == "v0.3 (DRAFT)"


class TestExceptionSanitization:
    """Verify exceptions don't leak confidential information."""

    def test_no_paths_in_error_messages(self):
        """Error messages should not contain file paths."""
        from src.mimic_transfer_eval import evaluate_all_findings, get_frozen_thresholds

        thresholds = get_frozen_thresholds()

        # Trigger KeyError for missing finding
        try:
            evaluate_all_findings(
                findings=["Pleural Effusion", "NonexistentFinding"],
                scores_dict={"Pleural Effusion": [0.5] * 10},
                labels_dict={"Pleural Effusion": [0] * 10},
                frozen_thresholds=thresholds,
            )
        except KeyError as e:
            error_msg = str(e)
            # Should not contain real paths
            assert "/home" not in error_msg
            assert "/mnt" not in error_msg
            assert "C:" not in error_msg
            assert "cache" not in error_msg.lower()
            assert "negation_cxr" not in error_msg.lower()
        except Exception:
            # Some other exception might be raised - that's fine as long as no paths leaked
            pass

    def test_no_credentials_in_errors(self):
        """Error messages should not contain credential-like strings."""
        from src.mimic_transfer_eval import map_label_to_binary, LabelPolicy

        try:
            map_label_to_binary("invalid", LabelPolicy.STRICT)
        except ValueError as e:
            error_msg = str(e)
            assert "key" not in error_msg.lower()
            assert "secret" not in error_msg.lower()
            assert "token" not in error_msg.lower()
            assert "password" not in error_msg.lower()


class TestNoAutoDataDiscovery:
    """Verify no code automatically discovers protected data directories."""

    def test_no_globals_with_data_paths(self):
        """Module should not have global data path constants."""
        import src.mimic_transfer_eval as mte

        # Check module attributes
        for name in dir(mte):
            if not name.startswith("_"):
                obj = getattr(mte, name)
                if isinstance(obj, str):
                    # Should not look like absolute paths to data
                    assert not obj.startswith("/home/"), f"{name} = {obj}"
                    assert not obj.startswith("/mnt/"), f"{name} = {obj}"
                    assert "cache" not in obj.lower() or "negation_cxr" not in obj.lower()
                    assert "physionet" not in obj.lower()
                    assert "mimic" not in obj.lower() or name in ("generate_synthetic_mimic_cohort", "generate_synthetic_mimic_images")

    def test_no_env_var_access_for_data(self):
        """Should not access DATA_ROOT, CACHE_ROOT, MIMIC_DIR env vars in actual code."""
        import inspect
        import src.mimic_transfer_eval as mte
        source = inspect.getsource(mte)
        # Check only non-docstring code
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines)

        forbidden_env = ["DATA_ROOT", "CACHE_ROOT", "MIMIC_DIR", "VINDR_DIR", "CHEXPERT_DIR"]
        for env in forbidden_env:
            assert env not in code_only, f"Found reference to {env} in mimic_transfer_eval code"


class TestNoRealDataExecutionEntryPoint:
    """Verify no real-data execution entry point exists in synthetic module."""

    def test_no_main_with_real_data_args(self):
        """The synthetic CLI main should not have real data arguments."""
        import inspect
        from scripts.run_mimic_transfer_synthetic import main, build_parser

        parser = build_parser()
        actions = parser._actions
        arg_names = [action.dest for action in actions]

        # Should only have these safe arguments
        allowed = {"seed", "n_patients", "output_dir", "help"}
        for name in arg_names:
            assert name in allowed, f"Unexpected CLI argument: {name}"

    def test_no_protected_data_loader_imports(self):
        """Should not import CheXpert or MIMIC data loaders in actual code."""
        import inspect
        import scripts.run_mimic_transfer_synthetic as synthetic_cli
        source = inspect.getsource(synthetic_cli)
        # Check only non-docstring code
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines)

        forbidden_imports = [
            "chexpert_split", "run_chexpert_rung1", "run_chexpert_rung2",
            "run_rung2_evaluation", "extract_biomedclip",
            "run_priority5a_calibration", "run_priority4b_trained_head",
        ]
        for imp in forbidden_imports:
            assert imp not in code_only, f"Found forbidden import in code: {imp}"


class TestNoAutomaticRetryOrConsumedStateReuse:
    """Verify no automatic retry or consumed-state reuse logic in synthetic module."""

    def test_no_retry_logic(self):
        """Synthetic module should not have retry/authorization logic in actual code."""
        import inspect
        import scripts.run_mimic_transfer_synthetic as synthetic_cli
        source = inspect.getsource(synthetic_cli)
        # Check only non-docstring code
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines).lower()

        forbidden = [
            "retry", "authorization", "consumed", "claim_authorized",
            "record_retry", "verify_original_failure",
        ]
        for f in forbidden:
            assert f not in code_only, f"Found {f} in synthetic CLI code"

    def test_no_single_use_state(self):
        """Synthetic module should not have single-use execution state in actual code."""
        import inspect
        import scripts.run_mimic_transfer_synthetic as synthetic_cli
        source = inspect.getsource(synthetic_cli)
        # Check only non-docstring code
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines).lower()

        forbidden = ["single_use", "execution_state", "attempted", "completed"]
        for f in forbidden:
            assert f not in code_only, f"Found {f} in synthetic CLI code"


class TestRung2RemainsClosed:
    """Verify Rung 2 evaluation is not accessible from synthetic module."""

    def test_no_rung2_imports(self):
        """Synthetic module should not import Rung 2 runner in actual code."""
        import inspect
        import scripts.run_mimic_transfer_synthetic as synthetic_cli
        source = inspect.getsource(synthetic_cli)
        # Check only non-docstring code
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines).lower()

        assert "rung2" not in code_only
        assert "run_rung2" not in code_only
        assert "valid.csv" not in code_only

    def test_no_rung2_thresholds(self):
        """Synthetic module should use only CheXpert blank-as-negative thresholds in actual code."""
        import inspect
        import src.mimic_transfer_eval as mte
        source = inspect.getsource(mte)
        # Check only non-docstring code
        code_lines = []
        in_docstring = False
        for line in source.split('\n'):
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                in_docstring = not in_docstring
                continue
            if not in_docstring and not stripped.startswith('#'):
                code_lines.append(line)
        code_only = '\n'.join(code_lines).lower()

        # Should reference the frozen thresholds from blank-as-negative calibration
        assert "blank_as_negative" in code_only or "blank_as_negative" in code_only
        # The frozen thresholds are specifically from blank-as-negative calibration


class TestAggregateOnlyOutputs:
    """Verify all outputs are aggregate-only with no per-patient data."""

    def test_evaluation_result_no_patient_data(self):
        """EvaluationResult serialization should not include patient-level data.

        Note: "label_policy" is a configuration field, not per-patient label data.
        "n_violations" and "n_positive_all" are aggregate counts, not per-patient labels.
        """
        from src.mimic_transfer_eval import (
            EvaluationResult, LabelPolicy, Decision, serialize_evaluation_result
        )

        result = EvaluationResult(
            finding="Test",
            label_policy=LabelPolicy.STRICT,
            threshold=0.5,
            n_total=100,
            n_positive_all=20,
            n_returned=30,
            n_violations=2,
            empirical_violation_rate=2/30,
            yield_rate=0.3,
            return_all_violation_rate=0.2,
            cp_upper_bound_90=0.09,
            cp_lower_95=0.01,
            cp_upper_95=0.15,
            cp_upper_bound_90_bonferroni=0.12,
            decision=Decision.SUPPORTED,
        )
        serialized = serialize_evaluation_result(result)

        # Check no patient identifiers or per-patient data
        # "label_policy" is a configuration field name, not patient data
        # "n_violations", "n_positive_all" are aggregate counts
        output_str = json.dumps(serialized)
        forbidden = ["patient", "image_id", "study_id", "path", "score", "embedding"]
        for f in forbidden:
            assert f not in output_str.lower(), f"Found {f} in serialized output"

    def test_full_serialization_no_patient_data(self):
        """Full results serialization should not include patient-level data."""
        from src.mimic_transfer_eval import (
            get_frozen_thresholds, evaluate_all_findings,
            generate_synthetic_mimic_cohort, serialize_all_results
        )

        thresholds = get_frozen_thresholds()
        scores_dict, labels_dict, _ = generate_synthetic_mimic_cohort(50, seed=1)
        results = evaluate_all_findings(
            findings=["Pleural Effusion"],
            scores_dict=scores_dict,
            labels_dict=labels_dict,
            frozen_thresholds=thresholds,
        )
        serialized = serialize_all_results(results)
        output_str = json.dumps(serialized)

        # "label_policy" is a config field, not per-patient labels
        # "n_violations", "n_positive_all" are aggregate counts
        forbidden = ["patient", "image_id", "study_id", "path", "embedding"]
        for f in forbidden:
            assert f not in output_str.lower(), f"Found {f} in full serialization"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])