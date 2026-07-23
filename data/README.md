# Local data directory

Only schemas belong in Git. Put local files under `data/local/`; that directory
is ignored.

Expected image manifest columns:

- `filename`: path relative to the image root;
- `labels`: comma-separated class codes;
- `group_id`: stable patient/group identifier;
- `source`: source dataset name;
- `group_kind`: `patient` or `record`.

Do not place named patient photographs, raw ECG headers, reports, ages, dates or
other identifying metadata in this repository.

