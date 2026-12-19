"""Readiness checks only. No TFM explanation algorithm or weight downloads."""

import argparse
import importlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def check(start_engine=False):
    result = {
        "python": platform.python_version(),
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "engine_requested": start_engine,
        "status": "unverified",
        "tfm_explanations": "not implemented",
        "packages": {},
    }
    for package in ["matlabengine", "tabpfn", "tabicl"]:
        try:
            result["packages"][package] = version(package)
        except PackageNotFoundError:
            result["packages"][package] = None
    if not start_engine:
        result["detail"] = (
            "Runtime not started. Use --engine on the licensed MATLAB laptop."
        )
        return result
    eng = None
    try:
        matlab = importlib.import_module("matlab")
        engine = importlib.import_module("matlab.engine")
        eng = engine.start_matlab()
        result["matlab_version"] = str(eng.version())
        result["license_exists"] = bool(eng.license("test", "MATLAB"))
        result["sqrt_81"] = float(eng.sqrt(81.0))
        matrix = matlab.double([[1.0, 2.0], [3.0, 4.0]])
        result["matrix_roundtrip"] = [list(row) for row in eng.plus(matrix, 1.0)]
        result["products"] = str(eng.eval("evalc('ver')"))
        passed = (
            result["license_exists"]
            and result["sqrt_81"] == 9.0
            and result["matrix_roundtrip"] == [[2.0, 3.0], [4.0, 5.0]]
        )
        result["status"] = "completed" if passed else "failed"
        result["detail"] = (
            "Engine readiness only. Model weights and TFM explanations need separate verification."
        )
    except ImportError:
        result["status"] = "unavailable"
        result["detail"] = "MATLAB Engine import unavailable in this interpreter."
    except Exception as exc:  # noqa: BLE001 - readiness must report runtime failures
        result["status"] = "failed"
        result["detail"] = f"MATLAB runtime check failed ({type(exc).__name__})."
    finally:
        if eng is not None:
            try:
                eng.quit()
                result["engine_closed"] = True
            except Exception as exc:  # noqa: BLE001 - record shutdown failures
                result["engine_closed"] = False
                result["status"] = "failed"
                result["detail"] = f"MATLAB shutdown failed ({type(exc).__name__})."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.engine)
    # Exclusive creation keeps previous evidence intact.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
