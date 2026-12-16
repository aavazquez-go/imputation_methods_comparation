#!/usr/bin/env python3
"""Verifica la integridad de la línea base v2 archivada.

Git no versiona el bit de escritura: el modo 0444 es protección sólo local y
un clon produce ficheros 0644. La garantía que viaja con git es esta
comprobación de los hashes de la tabla de
imputation_experiment_optuna_v2_baseline/README.md.

Uso: .venv/bin/python verify_baseline.py [directorio_a_verificar]
Salida: 0 si los 3 ficheros coinciden, 1 si falta o se alteró alguno.
"""

import hashlib
import re
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parent / "imputation_experiment_optuna_v2_baseline"
HASH_ROW = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", re.MULTILINE)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]).resolve() if argv else BASELINE
    try:
        table = (root / "README.md").read_text(encoding="utf-8")
    except OSError as exc:
        print(f"FALLO: no se puede leer la tabla de hashes: {exc}")
        return 1
    expected = dict(HASH_ROW.findall(table))
    if len(expected) != 3:
        print(f"FALLO: tabla de hashes incompleta en {root / 'README.md'}")
        return 1

    ok = True
    for name, digest in sorted(expected.items()):
        path = root / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        ok &= actual == digest
        print(f"{'OK   ' if actual == digest else 'FALLO'} {name}: {actual}")
    print("línea base OK" if ok else "línea base ALTERADA")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
