"""Read CSVs with stable IDs and explicit header and row contracts."""
import csv
from pathlib import Path

import pandas as pd

from core import Stop, require


def csv_layout(path, *, count_records=False):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        try:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            require(header and all(col.strip() for col in header) and len(set(header)) == len(header),
                    'CSV requires nonempty, unique column names')
            count = 0
            if count_records:
                for row in reader:
                    require(len(row)==len(header), f'CSV record ending on line {reader.line_num} has the wrong field count')
                    count += 1
        except csv.Error as exc:
            raise Stop(f'Malformed CSV: {exc}') from None
    return header, count

def csv_with_ids(path, ident, *, strict_rows=False, **kwargs):
    csv_layout(path,count_records=strict_rows)
    # Preserve literal IDs such as NA and 001 while retaining pandas missing-value
    # handling in feature and prediction columns.
    frame = pd.read_csv(path, converters={ident: str}, **kwargs)
    require(isinstance(frame.index,pd.RangeIndex), 'CSV inferred an index from extra row values')
    return frame

def check_ids(frame, ident):
    require(ident in frame and frame[ident].notna().all() and
            frame[ident].str.strip().ne('').all() and frame[ident].is_unique,
            'IDs must be present, nonmissing and unique')
